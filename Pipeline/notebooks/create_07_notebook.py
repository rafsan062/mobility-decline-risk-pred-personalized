import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Cell 1
cells.append(nbf.v4.new_markdown_cell("# 07 Explicit Non-Linear Personalization\n\nThis notebook evaluates a purely linear personalization model (`y = Wx + U*embed`) but massively expands its predictive capability by explicitly engineering non-linear feature interactions (polynomials, splines, interaction terms). This retains 100% interpretability while capturing complex clinical phenomena."))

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
cells.append(nbf.v4.new_markdown_cell("## 1. Data Loading and Feature Engineering"))

# Cell 4
code = """DATA_PATH = '../data/Longitudinal_Final_Data_V4_engineered.csv'
df = pd.read_csv(DATA_PATH)

print(f"Original Shape: {df.shape}")

# --- 1. Polynomial Terms (Exponential Risk) ---
df['Age_Squared'] = df['Age'] ** 2
df['Disease_Duration_Squared'] = df['No_of_years'] ** 2
df['UPDRS_III_Squared'] = df['UPDRS_III_Total'] ** 2

# --- 2. Interaction Terms (Compounding Risk) ---
# Gait x MoCA: High physical impairment + High cognitive impairment = huge risk
df['Gait_x_MoCA'] = df['Gait'] * df['MoCA Total Score']
# Postural Stability x Age
df['Postural_Stability_x_Age'] = df['Postural_Stability'] * df['Age']

# --- 3. Threshold / Spline Terms (Risk Spikes) ---
df['is_UPDRS_high'] = (df['UPDRS_III_Total'] > 30).astype(int)
df['is_MoCA_low'] = (df['MoCA Total Score'] < 26).astype(int)
df['is_Age_over_70'] = (df['Age'] > 70).astype(int)
df['is_Gait_impaired'] = (df['Gait'] > 1).astype(int)

TARGET_COL = 'Falls in next 12 months'
EXCLUDE_COLS = {'PATNO', 'EVENT_ID', 'VISIT_NUM', 'TOTAL_VISITS', TARGET_COL}
FEATURE_COLS = [c for c in df.columns if c not in EXCLUDE_COLS]

print(f"New Engineered Features Added. Total Features: {len(FEATURE_COLS)}")
"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 5
cells.append(nbf.v4.new_markdown_cell("## 2. Train/Val/Test Split"))

# Cell 6
code = """# Split Logic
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

print(f"Train: {len(train_df)} rows, {len(train_patnos)} patients")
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


# Cell 7
cells.append(nbf.v4.new_markdown_cell("## 3. Mathematical Model & Focal Loss\\n\\n### Mathematical Equation\\n**Explicit Non-Linear Personalized Model**:\\n$Prediction = \\\\sigma(W \\\\cdot [x_{linear}, x_{poly}, x_{interact}, x_{thresh}] + U \\\\cdot e_p + b)$\\n\\nWhere:\\n- $W$ = Global linear weights for all explicit clinical features AND engineered interactions\\n- $x$ = Expanded feature vector\\n- $U$ = Linear mapping for the patient embedding\\n- $e_p$ = Personalized patient embedding (learned dynamically)\\n- $\\\\sigma$ = Sigmoid activation for binary classification"))

# Cell 8
code = """class SimplePersonalizedModel(nn.Module):
    \"\"\"
    Prediction = sigmoid( W * [x_lin, x_poly, x_interact, x_thresh] + U * e_p + b )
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
        p = torch.sigmoid(inputs)
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1.0 - p_t)**self.gamma * ce_loss
        return loss.mean()"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 9
cells.append(nbf.v4.new_markdown_cell("## 4. Optuna Hyperparameter Optimization"))

# Cell 10
code = """def evaluate_online(model, eval_df, X_eval_np, y_eval_np, eval_patnos, embed_dim, online_lr, loss_fn):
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
        
        # Initialize zero embedding for unseen patient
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
    embed_dim = trial.suggest_categorical('embed_dim', [2, 4, 8, 16])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    online_lr = trial.suggest_float('online_lr', 1e-3, 1e-1, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
    epochs = trial.suggest_int('epochs', 20, 200, step=20)
    
    gamma = trial.suggest_float('gamma', 0.5, 3.0)
    alpha = trial.suggest_float('alpha', 0.5, 0.9)
    
    criterion = BinaryFocalLoss(alpha=alpha, gamma=gamma)
    model = SimplePersonalizedModel(X_train_np.shape[1], num_train_patients, embed_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(X_train_t, p_train_t)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()
        
    val_f1 = evaluate_online(model, val_df, X_val_np, y_val_np, val_patnos, embed_dim, online_lr, criterion)
    return val_f1

study = optuna.create_study(direction='maximize')
optuna.logging.set_verbosity(optuna.logging.WARNING)
print("Starting Hyperparameter Optimization...")
study.optimize(objective, n_trials=20, show_progress_bar=True)

print("\\nBest Validation Macro F1:", study.best_value)
print("Best Params:", study.best_params)"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 11
cells.append(nbf.v4.new_markdown_cell("## 5. Final Model Training & Test Set Evaluation"))

# Cell 12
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

# Train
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

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    all_labels_test, all_preds_test, 
    display_labels=['No Fall', 'Fall'], 
    cmap='Blues', normalize='true', ax=ax
)
ax.set_title('Explicit Non-Linear Personalization: Normalized CM')
plt.show()"""
cells.append(nbf.v4.new_code_cell(code))

# Cell 13
cells.append(nbf.v4.new_markdown_cell("## 6. Interpretability: Analyzing the Weights"))

# Cell 14
code = """# Extract the weights from the linear layer
global_weights = final_model.W.weight.detach().cpu().numpy().flatten()
feature_names = preprocessor.get_feature_names_out()

df_weights = pd.DataFrame({
    'Feature': feature_names,
    'Weight': global_weights
})

df_weights['Abs_Weight'] = df_weights['Weight'].abs()
df_weights = df_weights.sort_values(by='Abs_Weight', ascending=False).reset_index(drop=True)

print("=== TOP 15 MOST INFLUENTIAL FEATURES ===")
print(df_weights[['Feature', 'Weight']].head(15))

# Plot top 10
plt.figure(figsize=(10, 6))
top_10 = df_weights.head(10).sort_values(by='Weight', ascending=True)
colors = ['red' if w > 0 else 'blue' for w in top_10['Weight']]
plt.barh(top_10['Feature'], top_10['Weight'], color=colors)
plt.title('Top 10 Global Weights in the Personalized Linear Model')
plt.xlabel('Weight (Red=Increases Fall Risk, Blue=Decreases Fall Risk)')
plt.tight_layout()
plt.show()"""
cells.append(nbf.v4.new_code_cell(code))


nb['cells'] = cells

with open('07_Personalized_Explicit_NonLinear.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook 07_Personalized_Explicit_NonLinear.ipynb created successfully.")
