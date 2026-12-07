import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Cell 1
cells.append(nbf.v4.new_markdown_cell("# 08 Advanced Exploratory Personalization\n\nThis notebook is a research bake-off comparing two highly advanced but completely interpretable personalized architectures:\n\n1. **Model A (Massive Automated Interaction Discovery)**: Uses Polynomial Expansion + strong L1 (Lasso) regularization to force the model to autonomously discover and select only the most predictive interactions.\n2. **Model B (Neural GAMs)**: A Generalized Additive Model where every numerical feature gets its own individual neural network (shape function) to learn non-linear thresholds.\n\nBoth models use a novel **Time-Aware Online Adaptation** where the patient embedding decays if the clinical gap between visits is too large."))

# Cell 2
code = """import os, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder, PolynomialFeatures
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")"""
cells.append(nbf.v4.new_code_cell(code))

# Cell 3
cells.append(nbf.v4.new_markdown_cell("## 1. Data Loading & Time-Gap Engineering"))

# Cell 4
code = """DATA_PATH = '../data/Longitudinal_Final_Data_V4_engineered.csv'
df = pd.read_csv(DATA_PATH)

# Calculate "Time Since Last Visit" for the decay mechanism
df = df.sort_values(['PATNO', 'VISIT_NUM'])
df['Time_Since_Last'] = df.groupby('PATNO')['Months_to_next_visit'].shift(1)
df['Time_Since_Last'] = df['Time_Since_Last'].fillna(0.0) # Visit 1 has 0 gap

TARGET_COL = 'Falls in next 12 months'
EXCLUDE_COLS = {'PATNO', 'EVENT_ID', 'VISIT_NUM', 'TOTAL_VISITS', TARGET_COL, 'Months_to_next_visit'}
FEATURE_COLS = [c for c in df.columns if c not in EXCLUDE_COLS and c != 'Time_Since_Last']

# Train/Val/Test Split (Same exact robust patient grouping as before)
visit_counts = df.groupby('PATNO').size()
single_visit = visit_counts[visit_counts == 1].index.tolist()
multi_visit  = visit_counts[visit_counts > 1].index.tolist()
max_fall = df[df['PATNO'].isin(multi_visit)].groupby('PATNO')[TARGET_COL].max()

train_val_multi, test_multi = train_test_split(max_fall.index, test_size=0.20, random_state=SEED, stratify=max_fall.values)
train_val_max_fall = max_fall.loc[train_val_multi]
train_multi, val_multi = train_test_split(train_val_multi, test_size=0.25, random_state=SEED, stratify=train_val_max_fall.values)

train_patnos = single_visit + train_multi.tolist()
val_patnos   = val_multi.tolist()
test_patnos  = test_multi.tolist()

train_df = df[df['PATNO'].isin(train_patnos)].copy().sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)
val_df   = df[df['PATNO'].isin(val_patnos)].copy().sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)
test_df  = df[df['PATNO'].isin(test_patnos)].copy().sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)

cat_cols = [c for c in FEATURE_COLS if not is_numeric_dtype(train_df[c])]
num_cols = [c for c in FEATURE_COLS if c not in cat_cols]

# Create separate arrays for Model B (Neural GAMs which needs isolated numerical features)
# and for Model A (which will take the combined array and apply Polynomial expansion)

num_scaler = StandardScaler()
cat_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

# Numeric Arrays (for Neural GAM)
X_train_num = num_scaler.fit_transform(train_df[num_cols]).astype(np.float32)
X_val_num   = num_scaler.transform(val_df[num_cols]).astype(np.float32)
X_test_num  = num_scaler.transform(test_df[num_cols]).astype(np.float32)

# Categorical Arrays (for Neural GAM)
X_train_cat = cat_encoder.fit_transform(train_df[cat_cols]).astype(np.float32) if cat_cols else np.empty((len(train_df), 0), dtype=np.float32)
X_val_cat   = cat_encoder.transform(val_df[cat_cols]).astype(np.float32) if cat_cols else np.empty((len(val_df), 0), dtype=np.float32)
X_test_cat  = cat_encoder.transform(test_df[cat_cols]).astype(np.float32) if cat_cols else np.empty((len(test_df), 0), dtype=np.float32)

# Combined Arrays (for Poly-L1)
X_train_comb = np.hstack([X_train_num, X_train_cat])
X_val_comb   = np.hstack([X_val_num, X_val_cat])
X_test_comb  = np.hstack([X_test_num, X_test_cat])

# Expand with PolynomialFeatures for Model A
poly = PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)
X_train_poly = poly.fit_transform(X_train_comb).astype(np.float32)
X_val_poly   = poly.transform(X_val_comb).astype(np.float32)
X_test_poly  = poly.transform(X_test_comb).astype(np.float32)

print(f"Base Features: {X_train_comb.shape[1]} -> Poly Expanded Features: {X_train_poly.shape[1]}")

y_train_np = train_df[TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_val_np   = val_df[TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_test_np  = test_df[TARGET_COL].values.astype(np.float32).reshape(-1, 1)

time_train_np = train_df['Time_Since_Last'].values.astype(np.float32).reshape(-1, 1)
time_val_np   = val_df['Time_Since_Last'].values.astype(np.float32).reshape(-1, 1)
time_test_np  = test_df['Time_Since_Last'].values.astype(np.float32).reshape(-1, 1)

le_train = LabelEncoder()
patno_train_enc = le_train.fit_transform(train_df['PATNO'].values)
num_train_patients = len(le_train.classes_)

# Helper function to move to torch
def to_t(arr): return torch.tensor(arr, device=device)

y_train_t = to_t(y_train_np)
p_train_t = torch.tensor(patno_train_enc, dtype=torch.long, device=device)
time_train_t = to_t(time_train_np)"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 5
cells.append(nbf.v4.new_markdown_cell("## 2. Core Modules (Time Decay & Focal Loss)"))

# Cell 6
code = """class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        p = torch.sigmoid(inputs)
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1.0 - p_t)**self.gamma * ce_loss
        return loss.mean()

def compute_decay(time_gap, decay_rate):
    # time_gap is in months. decay_rate controls how fast it falls to 0.
    return torch.exp(-decay_rate * time_gap)"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 7
cells.append(nbf.v4.new_markdown_cell("## 3. Model A: Massive Interaction Discovery (Poly-L1)\\n\\n### Mathematical Equation\\n**Model A (Poly-L1)**:\\n$Prediction = \\\\sigma(W \\\\cdot x_{poly} + U \\\\cdot e_p \\\\cdot e^{-\\\\lambda \\\\Delta t} + b)$\\n\\nWhere:\\n- $x_{poly}$ = Autogenerated polynomial expanded features (degree 2)\\n- $L1$ Regularization applied to $W$ to strictly prune useless features.\\n- $\\\\lambda$ = Learned time-decay rate for the personalized embedding."))

# Cell 8
code = """class PolyL1PersonalizedModel(nn.Module):
    def __init__(self, num_poly_features, num_train_patients, embed_dim=2):
        super().__init__()
        self.W = nn.Linear(num_poly_features, 1)
        self.patient_embeds = nn.Embedding(num_train_patients, embed_dim)
        self.U = nn.Linear(embed_dim, 1, bias=False)
        self.decay_rate = nn.Parameter(torch.tensor([0.05])) # Learnable decay rate

    def forward(self, x_poly, patient_idx, time_gap):
        global_out = self.W(x_poly)
        personal_out = self.U(self.patient_embeds(patient_idx))
        decay = compute_decay(time_gap, F.relu(self.decay_rate))
        return global_out + (personal_out * decay)


def eval_online_poly(model, eval_df, X_poly_np, y_eval_np, time_eval_np, eval_patnos, embed_dim, online_lr, loss_fn):
    model.eval()
    for param in model.parameters(): param.requires_grad = False
        
    all_preds = []
    all_labels = []
    all_probs = []
    
    for pid in eval_patnos:
        mask = eval_df['PATNO'] == pid
        X_p = to_t(X_poly_np[mask.values])
        y_p = to_t(y_eval_np[mask.values])
        t_p = to_t(time_eval_np[mask.values])
        n_visits = X_p.shape[0]
        
        e_test = nn.Parameter(torch.zeros(1, embed_dim, device=device))
        opt = torch.optim.SGD([e_test], lr=online_lr)
        
        for v in range(n_visits):
            logits = model.W(X_p[v].unsqueeze(0)) + model.U(e_test) * compute_decay(t_p[v].unsqueeze(0), F.relu(model.decay_rate))
            if v >= 1:
                prob = torch.sigmoid(logits).item()
                all_preds.append(1 if prob >= 0.5 else 0)
                all_labels.append(int(y_p[v].item()))
                all_probs.append(prob)
                
            loss = loss_fn(logits, y_p[v].unsqueeze(0))
            opt.zero_grad(); loss.backward(); opt.step()
            
    for param in model.parameters(): param.requires_grad = True
    return f1_score(all_labels, all_preds, average='macro') if all_labels else 0.0

def objective_poly(trial):
    embed_dim = trial.suggest_categorical('embed_dim', [2, 4, 8])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    online_lr = trial.suggest_float('online_lr', 1e-3, 1e-1, log=True)
    l1_lambda = trial.suggest_float('l1_lambda', 1e-4, 1e-1, log=True) # Strong L1 penalty
    
    criterion = BinaryFocalLoss()
    model = PolyL1PersonalizedModel(X_train_poly.shape[1], num_train_patients, embed_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    X_t = to_t(X_train_poly)
    for epoch in range(50):
        optimizer.zero_grad()
        logits = model(X_t, p_train_t, time_train_t)
        # L1 Regularization to force sparse interactions
        l1_reg = torch.norm(model.W.weight, p=1)
        loss = criterion(logits, y_train_t) + l1_lambda * l1_reg
        loss.backward()
        optimizer.step()
        
    return eval_online_poly(model, val_df, X_val_poly, y_val_np, time_val_np, val_patnos, embed_dim, online_lr, criterion)

print("Running HPO for Model A (Poly-L1)...")
study_poly = optuna.create_study(direction='maximize')
optuna.logging.set_verbosity(optuna.logging.WARNING)
study_poly.optimize(objective_poly, n_trials=10, show_progress_bar=True)
print("Model A Best Val F1:", study_poly.best_value)"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 9
cells.append(nbf.v4.new_markdown_cell("## 4. Model B: Neural GAM (Shape Functions)\\n\\n### Mathematical Equation\\n**Model B (Neural GAM)**:\\n$Prediction = \\\\sigma(\\\\sum_{i} f_i(x_i) + W_{cat} \\\\cdot x_{cat} + U \\\\cdot e_p \\\\cdot e^{-\\\\lambda \\\\Delta t} + b)$\\n\\nWhere:\\n- $f_i$ = A miniature neural network (shape function) exclusively applied to continuous feature $x_i$.\\n- $W_{cat}$ = Global linear weights for categorical features.\\n- $\\\\lambda$ = Learned time-decay rate for the personalized embedding."))

# Cell 10
code = """class NeuralGAMPersonalizedModel(nn.Module):
    def __init__(self, num_numeric, num_categorical, num_train_patients, embed_dim=2, hidden_dim=8):
        super().__init__()
        # Each numerical feature gets a mini 2-layer MLP (Shape Function)
        self.shape_functions = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            ) for _ in range(num_numeric)
        ])
        
        self.W_cat = nn.Linear(num_categorical, 1, bias=False) if num_categorical > 0 else None
        self.b = nn.Parameter(torch.zeros(1))
        self.patient_embeds = nn.Embedding(num_train_patients, embed_dim)
        self.U = nn.Linear(embed_dim, 1, bias=False)
        self.decay_rate = nn.Parameter(torch.tensor([0.05]))

    def forward(self, x_num, x_cat, patient_idx, time_gap):
        # Sum all shape functions
        gam_out = 0
        for i, shape_fn in enumerate(self.shape_functions):
            gam_out += shape_fn(x_num[:, i:i+1])
            
        if self.W_cat is not None:
            gam_out += self.W_cat(x_cat)
            
        personal_out = self.U(self.patient_embeds(patient_idx))
        decay = compute_decay(time_gap, F.relu(self.decay_rate))
        
        return gam_out + self.b + (personal_out * decay)


def eval_online_gam(model, eval_df, X_num_np, X_cat_np, y_eval_np, time_eval_np, eval_patnos, embed_dim, online_lr, loss_fn):
    model.eval()
    for param in model.parameters(): param.requires_grad = False
        
    all_preds = []
    all_labels = []
    all_probs = []
    
    for pid in eval_patnos:
        mask = eval_df['PATNO'] == pid
        X_n = to_t(X_num_np[mask.values])
        X_c = to_t(X_cat_np[mask.values])
        y_p = to_t(y_eval_np[mask.values])
        t_p = to_t(time_eval_np[mask.values])
        n_visits = X_n.shape[0]
        
        e_test = nn.Parameter(torch.zeros(1, embed_dim, device=device))
        opt = torch.optim.SGD([e_test], lr=online_lr)
        
        for v in range(n_visits):
            xn_v = X_n[v].unsqueeze(0)
            xc_v = X_c[v].unsqueeze(0)
            
            gam_out = 0
            for i, shape_fn in enumerate(model.shape_functions):
                gam_out += shape_fn(xn_v[:, i:i+1])
            if model.W_cat is not None: gam_out += model.W_cat(xc_v)
            
            logits = gam_out + model.b + model.U(e_test) * compute_decay(t_p[v].unsqueeze(0), F.relu(model.decay_rate))
            
            if v >= 1:
                prob = torch.sigmoid(logits).item()
                all_preds.append(1 if prob >= 0.5 else 0)
                all_labels.append(int(y_p[v].item()))
                all_probs.append(prob)
                
            loss = loss_fn(logits, y_p[v].unsqueeze(0))
            opt.zero_grad(); loss.backward(); opt.step()
            
    for param in model.parameters(): param.requires_grad = True
    return f1_score(all_labels, all_preds, average='macro') if all_labels else 0.0

def objective_gam(trial):
    embed_dim = trial.suggest_categorical('embed_dim', [2, 4, 8])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    online_lr = trial.suggest_float('online_lr', 1e-3, 1e-1, log=True)
    
    criterion = BinaryFocalLoss()
    model = NeuralGAMPersonalizedModel(X_train_num.shape[1], X_train_cat.shape[1], num_train_patients, embed_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    X_n_t = to_t(X_train_num)
    X_c_t = to_t(X_train_cat)
    for epoch in range(50):
        optimizer.zero_grad()
        logits = model(X_n_t, X_c_t, p_train_t, time_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()
        
    return eval_online_gam(model, val_df, X_val_num, X_val_cat, y_val_np, time_val_np, val_patnos, embed_dim, online_lr, criterion)

print("Running HPO for Model B (Neural GAM)...")
study_gam = optuna.create_study(direction='maximize')
study_gam.optimize(objective_gam, n_trials=10, show_progress_bar=True)
print("Model B Best Val F1:", study_gam.best_value)"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 11
cells.append(nbf.v4.new_markdown_cell("## 5. Final Evaluation (Test Set)"))

# Cell 12
code = """# Determine Winner
if study_poly.best_value >= study_gam.best_value:
    print("\\nWINNER: Model A (Poly-L1)")
    best_study = study_poly
    is_poly = True
else:
    print("\\nWINNER: Model B (Neural GAM)")
    best_study = study_gam
    is_poly = False

print("Best Parameters:", best_study.best_params)

# Train the winning model fully and evaluate on Test set
criterion = BinaryFocalLoss()
best_embed_dim = best_study.best_params['embed_dim']
best_lr = best_study.best_params['lr']
best_online_lr = best_study.best_params['online_lr']

train_losses = []

if is_poly:
    final_model = PolyL1PersonalizedModel(X_train_poly.shape[1], num_train_patients, best_embed_dim).to(device)
    optimizer = torch.optim.Adam(final_model.parameters(), lr=best_lr)
    X_t = to_t(X_train_poly)
    l1_lambda = best_study.best_params['l1_lambda']
    for epoch in range(100):
        optimizer.zero_grad()
        logits = final_model(X_t, p_train_t, time_train_t)
        l1_reg = torch.norm(final_model.W.weight, p=1)
        loss = criterion(logits, y_train_t) + l1_lambda * l1_reg
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
        
    # Test Evaluation
    final_model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for param in final_model.parameters(): param.requires_grad = False
    
    for pid in test_patnos:
        mask = test_df['PATNO'] == pid
        X_p = to_t(X_test_poly[mask.values])
        y_p = to_t(y_test_np[mask.values])
        t_p = to_t(time_test_np[mask.values])
        
        e_test = nn.Parameter(torch.zeros(1, best_embed_dim, device=device))
        opt = torch.optim.SGD([e_test], lr=best_online_lr)
        
        for v in range(X_p.shape[0]):
            logits = final_model.W(X_p[v].unsqueeze(0)) + final_model.U(e_test) * compute_decay(t_p[v].unsqueeze(0), F.relu(final_model.decay_rate))
            if v >= 1:
                prob = torch.sigmoid(logits).item()
                all_preds.append(1 if prob >= 0.5 else 0)
                all_labels.append(int(y_p[v].item()))
                all_probs.append(prob)
            loss = criterion(logits, y_p[v].unsqueeze(0))
            opt.zero_grad(); loss.backward(); opt.step()
else:
    final_model = NeuralGAMPersonalizedModel(X_train_num.shape[1], X_train_cat.shape[1], num_train_patients, best_embed_dim).to(device)
    optimizer = torch.optim.Adam(final_model.parameters(), lr=best_lr)
    X_n_t = to_t(X_train_num)
    X_c_t = to_t(X_train_cat)
    for epoch in range(100):
        optimizer.zero_grad()
        logits = final_model(X_n_t, X_c_t, p_train_t, time_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
        
        # Test Evaluation
    final_model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for param in final_model.parameters(): param.requires_grad = False
    
    for pid in test_patnos:
        mask = test_df['PATNO'] == pid
        X_n = to_t(X_test_num[mask.values])
        X_c = to_t(X_test_cat[mask.values])
        y_p = to_t(y_test_np[mask.values])
        t_p = to_t(time_test_np[mask.values])
        
        e_test = nn.Parameter(torch.zeros(1, best_embed_dim, device=device))
        opt = torch.optim.SGD([e_test], lr=best_online_lr)
        
        for v in range(X_n.shape[0]):
            gam_out = 0
            for i, shape_fn in enumerate(final_model.shape_functions):
                gam_out += shape_fn(X_n[v, i:i+1].unsqueeze(0))
            if final_model.W_cat is not None: gam_out += final_model.W_cat(X_c[v].unsqueeze(0))
            
            logits = gam_out + final_model.b + final_model.U(e_test) * compute_decay(t_p[v].unsqueeze(0), F.relu(final_model.decay_rate))
            
            if v >= 1:
                prob = torch.sigmoid(logits).item()
                all_preds.append(1 if prob >= 0.5 else 0)
                all_labels.append(int(y_p[v].item()))
                all_probs.append(prob)
                
            loss = criterion(logits, y_p[v].unsqueeze(0))
            opt.zero_grad(); loss.backward(); opt.step()

# Plot Training Loss
plt.figure(figsize=(8, 5))
plt.plot(range(1, 101), train_losses, label='Train Loss')
plt.title('Winning Model Training Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# Final Metrics
print("\\n=== FINAL TEST SET EVALUATION ===")
print(classification_report(all_labels, all_preds, target_names=['No Fall', 'Fall']))

macro_f1 = f1_score(all_labels, all_preds, average='macro')
binary_f1 = f1_score(all_labels, all_preds, average='binary')
auc = roc_auc_score(all_labels, all_probs)

print(f"Macro F1: {macro_f1:.4f}")
print(f"Binary F1: {binary_f1:.4f}")
print(f"ROC-AUC: {auc:.4f}")
print(f"Learned Decay Rate (lambda): {F.relu(final_model.decay_rate).item():.4f}")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    all_labels, all_preds, 
    display_labels=['No Fall', 'Fall'], 
    cmap='Blues', normalize='true', ax=ax
)
title = 'Poly-L1' if is_poly else 'Neural GAM'
ax.set_title(f'Winner: {title} (Normalized CM)')
plt.show()"""
cells.append(nbf.v4.new_code_cell(code))

nb['cells'] = cells

with open('08_Advanced_Interpretable_Personalization.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook 08_Advanced_Interpretable_Personalization.ipynb created successfully.")
