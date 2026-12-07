import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Cell 1
cells.append(nbf.v4.new_markdown_cell("# 06 Personalized Linear Model (Binary)\n\nThis notebook uses the `SimplePersonalizedModel` framework adapted for the binary classification task (`Falls in next 12 months`). It includes a robust Validation split for Hyperparameter Optimization (HPO) via Optuna and uses Focal Loss to handle class imbalance."))

# Cell 2
code = """import os, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, f1_score, ConfusionMatrixDisplay
from pandas.api.types import is_numeric_dtype
import matplotlib.pyplot as plt

try:
    import optuna
except ImportError:
    !pip install optuna
    import optuna

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

print(f"PyTorch version : {torch.__version__}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device          : {device}")"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 3
cells.append(nbf.v4.new_markdown_cell("## 1. Data Loading and Splitting (Train / Val / Test)"))

# Cell 4
code = """DATA_PATH = '../data/Longitudinal_Final_Data_V4_engineered.csv'
df = pd.read_csv(DATA_PATH)

TARGET_COL = 'Falls in next 12 months'
EXCLUDE_COLS = {'PATNO', 'EVENT_ID', 'VISIT_NUM', 'TOTAL_VISITS', TARGET_COL}
FEATURE_COLS = [c for c in df.columns if c not in EXCLUDE_COLS]

print(f"Shape: {df.shape}  |  Patients: {df['PATNO'].nunique()}")
print(f"Target distribution:\\n{df[TARGET_COL].value_counts(dropna=False)}")

# Split Logic
visit_counts = df.groupby('PATNO').size()
single_visit = visit_counts[visit_counts == 1].index.tolist()
multi_visit  = visit_counts[visit_counts > 1].index.tolist()

# We stratify multi-visit patients by their maximum fall value
max_fall = df[df['PATNO'].isin(multi_visit)].groupby('PATNO')[TARGET_COL].max()

# Split 1: Extract 20% for Final Test
train_val_multi, test_multi = train_test_split(
    max_fall.index.tolist(), test_size=0.20, random_state=SEED, stratify=max_fall.values
)

# Split 2: Extract 20% (of total) for Validation from the remaining 80% (i.e. 25% of train_val)
train_val_max_fall = max_fall.loc[train_val_multi]
train_multi, val_multi = train_test_split(
    train_val_multi, test_size=0.25, random_state=SEED, stratify=train_val_max_fall.values
)

# Combine single visits into training
train_patnos = single_visit + train_multi
val_patnos   = val_multi
test_patnos  = test_multi

train_df = df[df['PATNO'].isin(train_patnos)].copy().sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)
val_df   = df[df['PATNO'].isin(val_patnos)].copy().sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)
test_df  = df[df['PATNO'].isin(test_patnos)].copy().sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)

print(f"\\nTrain: {len(train_df)} rows, {len(train_patnos)} patients")
print(f"Val  : {len(val_df)} rows, {len(val_patnos)} patients")
print(f"Test : {len(test_df)} rows, {len(test_patnos)} patients")

# Preprocessing
cat_cols = [c for c in FEATURE_COLS if not is_numeric_dtype(train_df[c])]
num_cols = [c for c in FEATURE_COLS if c not in cat_cols]

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
], remainder='drop')

X_train_np = preprocessor.fit_transform(train_df[FEATURE_COLS]).astype(np.float32)
X_val_np   = preprocessor.transform(val_df[FEATURE_COLS]).astype(np.float32)
X_test_np  = preprocessor.transform(test_df[FEATURE_COLS]).astype(np.float32)

y_train_np = train_df[TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_val_np   = val_df[TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_test_np  = test_df[TARGET_COL].values.astype(np.float32).reshape(-1, 1)

# Encode patients for embeddings
le_train = LabelEncoder()
patno_train_enc = le_train.fit_transform(train_df['PATNO'].values)
num_train_patients = len(le_train.classes_)

X_train_t = torch.tensor(X_train_np, dtype=torch.float32, device=device)
y_train_t = torch.tensor(y_train_np, dtype=torch.float32, device=device)
p_train_t = torch.tensor(patno_train_enc, dtype=torch.long, device=device)"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 5
cells.append(nbf.v4.new_markdown_cell("## 2. Models & Loss Setup\\n\\n### Mathematical Equation\\n**Linear Personalized Model**:\\n$Prediction = \\\\sigma(W \\\\cdot x + U \\\\cdot e_p + b)$\\n\\nWhere:\\n- $W$ = Global linear weights for all clinical features\\n- $x$ = Patient's clinical features at current visit\\n- $U$ = Linear mapping for the patient embedding\\n- $e_p$ = Personalized patient embedding (learned dynamically per patient)\\n- $\\\\sigma$ = Sigmoid activation for binary classification"))

# Cell 6
code = """class SimplePersonalizedModel(nn.Module):

    \"\"\"
    logits = W*x + b + U*e_p
    For binary classification, the output is a single logit.
    \"\"\"
    def __init__(self, num_features, num_train_patients, embed_dim=2):
        super().__init__()
        self.W = nn.Linear(num_features, 1)
        self.patient_embeds = nn.Embedding(num_train_patients, embed_dim)
        self.U = nn.Linear(embed_dim, 1, bias=False)

    def forward(self, x, patient_idx):
        global_out   = self.W(x)
        personal_out = self.U(self.patient_embeds(patient_idx))
        return global_out + personal_out


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        # inputs are logits, targets are 0.0 or 1.0
        p = torch.sigmoid(inputs)
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        
        # p_t is the model's predicted probability for the true class
        p_t = p * targets + (1 - p) * (1 - targets)
        
        # alpha_t is alpha for positive class, 1-alpha for negative
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        loss = alpha_t * (1.0 - p_t)**self.gamma * ce_loss
        return loss.mean()"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 7
cells.append(nbf.v4.new_markdown_cell("## 3. Optuna Hyperparameter Optimization"))

# Cell 8
code = """def evaluate_online(model, eval_df, X_eval_np, y_eval_np, eval_patnos, embed_dim, online_lr, loss_fn):
    \"\"\" Evaluates test/val patients dynamically using online learning on embeddings. \"\"\"
    model.eval()
    
    # Freeze global layers
    for param in model.parameters():
        param.requires_grad = False
        
    all_preds = []
    all_labels = []
    
    for pid in eval_patnos:
        mask = eval_df['PATNO'] == pid
        X_patient = torch.tensor(X_eval_np[mask.values], dtype=torch.float32, device=device)
        y_patient = torch.tensor(y_eval_np[mask.values], dtype=torch.float32, device=device)
        n_visits = X_patient.shape[0]
        
        # Initialize zero embedding for the unseen patient
        e_test = nn.Parameter(torch.zeros(1, embed_dim, device=device))
        opt = torch.optim.SGD([e_test], lr=online_lr)
        
        for v in range(n_visits):
            x_v = X_patient[v].unsqueeze(0)
            y_v = y_patient[v].unsqueeze(0)
            
            global_out = model.W(x_v)
            personal_out = model.U(e_test)
            logits = global_out + personal_out
            
            # Predict and evaluate on Row 2+
            if v >= 1:
                prob = torch.sigmoid(logits).item()
                pred = 1 if prob >= 0.5 else 0
                all_preds.append(pred)
                all_labels.append(int(y_v.item()))
                
            # Update embedding based on current observation
            loss = loss_fn(logits, y_v)
            opt.zero_grad()
            loss.backward()
            opt.step()
            
    # Unfreeze globally
    for param in model.parameters():
        param.requires_grad = True
        
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    return macro_f1


def objective(trial):
    # Hyperparameters
    embed_dim = trial.suggest_categorical('embed_dim', [2, 4, 8, 16])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    online_lr = trial.suggest_float('online_lr', 1e-3, 1e-1, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
    epochs = trial.suggest_int('epochs', 20, 200, step=20)
    
    # Focal Loss params
    gamma = trial.suggest_float('gamma', 0.5, 3.0)
    alpha = trial.suggest_float('alpha', 0.5, 0.9) # Higher alpha since positive class is minority
    
    criterion = BinaryFocalLoss(alpha=alpha, gamma=gamma)
    
    model = SimplePersonalizedModel(X_train_np.shape[1], num_train_patients, embed_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Training Loop
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(X_train_t, p_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()
        
    # Evaluate on Validation Set using online adaptation
    val_f1 = evaluate_online(model, val_df, X_val_np, y_val_np, val_patnos, embed_dim, online_lr, criterion)
    
    return val_f1

# Only run 15 trials to save time during this iteration
study = optuna.create_study(direction='maximize')
optuna.logging.set_verbosity(optuna.logging.WARNING)
print("Starting Hyperparameter Optimization...")
study.optimize(objective, n_trials=15, show_progress_bar=True)

print("\\nBest Validation Macro F1:", study.best_value)
print("Best Params:", study.best_params)"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 9
cells.append(nbf.v4.new_markdown_cell("## 4. Final Model Training & Evaluation"))

# Cell 10
code = """best_params = study.best_params
best_embed_dim = best_params['embed_dim']
best_lr = best_params['lr']
best_online_lr = best_params['online_lr']
best_wd = best_params['weight_decay']
best_epochs = best_params['epochs']
best_alpha = best_params['alpha']
best_gamma = best_params['gamma']

final_criterion = BinaryFocalLoss(alpha=best_alpha, gamma=best_gamma)
final_model = SimplePersonalizedModel(X_train_np.shape[1], num_train_patients, best_embed_dim).to(device)
final_optimizer = torch.optim.Adam(final_model.parameters(), lr=best_lr, weight_decay=best_wd)

# Train Final Model on Train Set
final_model.train()
train_losses = []
for epoch in range(best_epochs):
    final_optimizer.zero_grad()
    logits = final_model(X_train_t, p_train_t)
    loss = final_criterion(logits, y_train_t)
    loss.backward()
    final_optimizer.step()
    train_losses.append(loss.item())

# Plot Training Loss
plt.figure(figsize=(8, 5))
plt.plot(range(1, best_epochs+1), train_losses, label='Train Focal Loss')
plt.title('Final Model Training Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# Evaluate on Test Set
final_model.eval()
for param in final_model.parameters():
    param.requires_grad = False

all_preds_test = []
all_labels_test = []
all_probs_test = []

for pid in test_patnos:
    mask = test_df['PATNO'] == pid
    X_patient = torch.tensor(X_test_np[mask.values], dtype=torch.float32, device=device)
    y_patient = torch.tensor(y_test_np[mask.values], dtype=torch.float32, device=device)
    n_visits = X_patient.shape[0]
    
    e_test = nn.Parameter(torch.zeros(1, best_embed_dim, device=device))
    opt = torch.optim.SGD([e_test], lr=best_online_lr)
    
    for v in range(n_visits):
        x_v = X_patient[v].unsqueeze(0)
        y_v = y_patient[v].unsqueeze(0)
        
        global_out = final_model.W(x_v)
        personal_out = final_model.U(e_test)
        logits = global_out + personal_out
        
        if v >= 1:
            prob = torch.sigmoid(logits).item()
            pred = 1 if prob >= 0.5 else 0
            all_preds_test.append(pred)
            all_labels_test.append(int(y_v.item()))
            all_probs_test.append(prob)
            
        loss = final_criterion(logits, y_v)
        opt.zero_grad()
        loss.backward()
        opt.step()

# Metrics
print("\\n=== FINAL EVALUATION REPORT (TEST SET ROW 2+) ===")
print(classification_report(all_labels_test, all_preds_test, target_names=['No Fall', 'Fall']))

macro_f1 = f1_score(all_labels_test, all_preds_test, average='macro')
binary_f1 = f1_score(all_labels_test, all_preds_test, average='binary')
auc = roc_auc_score(all_labels_test, all_probs_test)

print(f"Macro F1: {macro_f1:.4f}")
print(f"Binary F1: {binary_f1:.4f}")
print(f"ROC-AUC: {auc:.4f}")

# Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    all_labels_test, all_preds_test, 
    display_labels=['No Fall', 'Fall'], 
    cmap='Blues', normalize='true', ax=ax
)
ax.set_title('Personalized Linear Model: Normalized CM')
plt.show()"""
cells.append(nbf.v4.new_code_cell(code))


nb['cells'] = cells

with open('06_Personalized_Linear_Model.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook 06_Personalized_Linear_Model.ipynb created successfully.")
