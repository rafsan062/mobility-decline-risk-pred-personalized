import pandas as pd
import numpy as np
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torch.nn.utils.rnn import pad_sequence
    TORCH_AVAILABLE = True
except ImportError:
    # Provide dummy class to avoid NameError during import
    class Dataset: pass
    TORCH_AVAILABLE = False

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from pandas.api.types import is_numeric_dtype

EXCLUDE = {'PATNO', 'EVENT_ID', 'VISIT_NUM', 'TOTAL_VISITS', 'Falls in next 12 months'}
BASELINE_FEATURES = [
    'No_of_years', 'Age', 'Postural instability present at dx?',
    'Rigidity present at diagnosis?', 'Dopaminergic therapy started for participant',
    'MoCA Total Score', 'Freezing of gait in past 12 months',
    'lightheaded after standing', 'fainted', 'Total Depression Score',
    'able_weighted_score', 'MDS-UPDRS PartIV score', 'MDS-UPDRS Part I Score',
    'BMI', 'Daytime_Sleepiness', 'Urinary_Problems',
    'Gait', 'Postural_Stability', 'Hoehn_And_Yahr_Stage', 'Postural_hypotension'
]

def get_data_split(df, target_col='Falls in next 12 months'):
    row_counts = df.groupby('PATNO').size()
    single_row_patnos = row_counts[row_counts == 1].index.tolist()
    multi_row_patnos = row_counts[row_counts > 1].index.tolist()

    patient_max_fall = df[df['PATNO'].isin(multi_row_patnos)].groupby('PATNO')[target_col].max()
    train_multi_patnos, test_multi_patnos = train_test_split(
        patient_max_fall.index.tolist(), test_size=0.20, random_state=42, stratify=patient_max_fall.values
    )

    train_patnos = single_row_patnos + train_multi_patnos
    test_patnos = test_multi_patnos

    train_df = df[df['PATNO'].isin(train_patnos)].copy()
    test_df = df[df['PATNO'].isin(test_patnos)].copy()

    return train_df, test_df

def preprocess_data(df, feature_set='49_extended', target_col='Falls in next 12 months'):
    train_df, test_df = get_data_split(df, target_col)
    
    if feature_set == 'baseline':
        feature_cols = BASELINE_FEATURES
    else:
        feature_cols = [c for c in train_df.columns if c not in EXCLUDE]
        
    cat_cols = [c for c in feature_cols if not is_numeric_dtype(train_df[c])]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    
    preprocessor = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scl', StandardScaler())]), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_cols)
    ], remainder='drop')
    
    preprocessor.fit(train_df)
    
    X_train = preprocessor.transform(train_df)
    X_test = preprocessor.transform(test_df)
    
    y_train = train_df[target_col].values
    y_test = test_df[target_col].values
    
    le_patno = LabelEncoder()
    df['PATNO_ENC'] = le_patno.fit_transform(df['PATNO'])
    
    train_df['PATNO_ENC'] = le_patno.transform(train_df['PATNO'])
    test_df['PATNO_ENC'] = le_patno.transform(test_df['PATNO'])
    
    patno_train = train_df['PATNO_ENC'].values
    patno_test = test_df['PATNO_ENC'].values
    visit_train = train_df['VISIT_NUM'].values
    visit_test = test_df['VISIT_NUM'].values
    
    return (X_train, y_train, patno_train, visit_train), (X_test, y_test, patno_test, visit_test), preprocessor, le_patno, train_df, test_df

class StaticDataset(Dataset):
    def __init__(self, X, y, patno, visit):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for Deep Learning datasets. Install it with: pip install torch")
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.patno = torch.tensor(patno, dtype=torch.long)
        self.visit = torch.tensor(visit, dtype=torch.long)
        self.mask = torch.tensor((visit >= 2).astype(int), dtype=torch.bool)
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.patno[idx], self.visit[idx], self.mask[idx]

class SequentialDataset(Dataset):
    def __init__(self, X, y, patno, visit):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for Deep Learning datasets. Install it with: pip install torch")
        self.patients = np.unique(patno)
        self.sequences = []
        self.targets = []
        self.patnos = []
        self.visits = []
        self.masks = []
        
        df = pd.DataFrame({'PATNO': patno, 'VISIT_NUM': visit})
        
        for p in self.patients:
            idx = df[df['PATNO'] == p].index.values
            idx = idx[np.argsort(df.loc[idx, 'VISIT_NUM'].values)]
            
            self.sequences.append(torch.tensor(X[idx], dtype=torch.float32))
            self.targets.append(torch.tensor(y[idx], dtype=torch.long))
            self.patnos.append(torch.tensor(p, dtype=torch.long))
            self.visits.append(torch.tensor(visit[idx], dtype=torch.long))
            self.masks.append(torch.tensor((visit[idx] >= 2).astype(int), dtype=torch.bool))

    def __len__(self):
        return len(self.patients)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx], self.patnos[idx], self.visits[idx], self.masks[idx]

def seq_collate_fn(batch):
    sequences, targets, patnos, visits, masks = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences])
    padded_seqs = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    padded_targets = pad_sequence(targets, batch_first=True, padding_value=-1)
    padded_masks = pad_sequence(masks, batch_first=True, padding_value=False)
    padded_visits = pad_sequence(visits, batch_first=True, padding_value=0)
    patnos = torch.stack(patnos)
    return padded_seqs, padded_targets, lengths, patnos, padded_visits, padded_masks

def get_dataloaders(df, model_type='MLP', feature_set='49_extended', batch_size=32):
    train_data, test_data, preprocessor, le_patno, train_df, test_df = preprocess_data(df, feature_set)
    
    if model_type in ['GRU', 'NME']:
        if not TORCH_AVAILABLE: raise ImportError("PyTorch required.")
        train_dataset = SequentialDataset(*train_data)
        test_dataset = SequentialDataset(*test_data)
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=seq_collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=seq_collate_fn)
    else:
        if not TORCH_AVAILABLE: raise ImportError("PyTorch required.")
        train_dataset = StaticDataset(*train_data)
        test_dataset = StaticDataset(*test_data)
        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
    return train_loader, test_loader, preprocessor, le_patno, train_data, test_data, train_df, test_df
