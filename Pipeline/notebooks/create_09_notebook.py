#!/usr/bin/env python3
"""Generate / overwrite 09_Personalized_ANN_WarmStart.ipynb with Version A (concat) and B (FiLM)."""
import json
from pathlib import Path

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": [],
}


def md(src: str) -> None:
    lines = src.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": lines})


def code(src: str) -> None:
    lines = src.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    nb["cells"].append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": lines,
        }
    )


md(
    """# 09 Nonlinear Personalization: Concat-MLP (A) vs FiLM (B)

This notebook upgrades notebook `06`'s personalization idea. The additive model

$$
\\hat{y} = \\sigma\\big(f(x) + U e\\big)
$$

only lets the embedding **shift** risk. Here we test two ways for $e$ to **change how features are used**:

| Version | Name | Idea |
|---------|------|------|
| **A** | Concat-MLP | $\\hat{y} = \\sigma(\\mathrm{MLP}([x; e]))$ |
| **B** | FiLM | embedding scales/shifts a hidden representation of $x$ |

Both use **warm-start** $e_0 = g_\\phi(x_0)$ and online SGD on $e$ only (same few-visit story as `06`).

---

### Leakage-safe prep
- Raw `V3.csv` → patient split first → train-only imputation (`preprocess.py`)
- Exclude `Months_to_next_visit`
- After HPO: refit on train+val, evaluate on held-out test
"""
)

code(
    """import os, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score, f1_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

try:
    import optuna
except ImportError:
    get_ipython().system('pip install optuna')
    import optuna

import preprocess as pp

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

print(f"PyTorch version : {torch.__version__}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device          : {device}")
"""
)

md(
    r"""## 1. Why additive personalization is not enough

### Notebook 06 / early ANN (additive)

$$
\hat{y} = \sigma\big(f_\theta(x) + U e\big)
$$

$e$ only adds a patient-specific **bias**. The slope of gait, MoCA, etc. is the same for everyone.

### Goal here: nonlinear personalization

We want the **effect of $x$ to depend on $e$** — i.e. interactions between clinical features and the patient embedding.

With few visits, we still:
1. Warm-start $e_0 = g_\phi(x_0)$
2. Freeze the network at test time
3. Online-update **only** $e$
"""
)

md("""## 2. Data Loading and Splitting""")

code(
    """raw = pp.load_raw_v3('../data/Longitudinal_Final_Data_V3.csv')
splits = pp.prepare_splits(raw, with_val=True, seed=SEED)
train_df, val_df, test_df = splits['train_df'], splits['val_df'], splits['test_df']
pp.print_split_summary(splits, with_val=True)

train_patnos = train_df['PATNO'].unique().tolist()
val_patnos = val_df['PATNO'].unique().tolist()
test_patnos = test_df['PATNO'].unique().tolist()

FEATURE_COLS = pp.feature_columns(train_df)
preprocessor, FEATURE_COLS, num_cols, cat_cols = pp.build_preprocessor(train_df, FEATURE_COLS)

X_train_np = preprocessor.fit_transform(train_df[FEATURE_COLS]).astype(np.float32)
X_val_np   = preprocessor.transform(val_df[FEATURE_COLS]).astype(np.float32)
X_test_np  = preprocessor.transform(test_df[FEATURE_COLS]).astype(np.float32)

y_train_np = train_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_val_np   = val_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_test_np  = test_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)

le_train = LabelEncoder()
patno_train_enc = le_train.fit_transform(train_df['PATNO'].values)
num_train_patients = len(le_train.classes_)

X_train_t = torch.tensor(X_train_np, dtype=torch.float32, device=device)
y_train_t = torch.tensor(y_train_np, dtype=torch.float32, device=device)
p_train_t = torch.tensor(patno_train_enc, dtype=torch.long, device=device)

print(f"X_train: {X_train_np.shape}  |  train patients: {num_train_patients}")
print(f"Months_to_next_visit in features? {'Months_to_next_visit' in FEATURE_COLS}")
"""
)

md(
    r"""## 3. Version A — Concat-MLP (nonlinear personalization)

### Math

$$
\hat{y}_t = \sigma\Big(\mathrm{MLP}_\theta\big([x_t;\, e_{p,t}]\big)\Big)
$$

$[x; e]$ means concatenate clinical features and the patient embedding, then pass through a small MLP.

Because of hidden ReLU layers, terms like $\mathrm{ReLU}(w_1 x + w_2 e + b)$ appear — so the contribution of $x$ **depends on** $e$.

```
x ──┐
    ├──► [x ; e] ──► MLP_θ ──► logit ──► σ ──► P(fall)
e ──┘

Warm start:  x_0 ──► g_φ ──► e_0
```

### Training loss

$$
\mathcal{L} = \mathcal{L}_{\mathrm{focal}}(\hat{y}, y) + \lambda \lVert g_\phi(x) - \mathrm{sg}(e_p)\rVert_2^2
$$

Table embeddings $e_p$ are used in training; $g_\phi$ learns to predict them for warm start at test time.
"""
)

md(
    r"""## 4. Version B — FiLM (Feature-wise Linear Modulation)

### Math

$$
h = \mathrm{MLP}_x(x) \in \mathbb{R}^{d_h}
$$

$$
(\gamma, \beta) = W_e e + b_e, \quad \gamma,\beta \in \mathbb{R}^{d_h}
$$

$$
\hat{y} = \sigma\big(w^\top (\gamma \odot h + \beta) + b\big)
$$

- $\mathrm{MLP}_x$ builds a nonlinear representation of clinical features
- embedding $e$ produces **per-channel scale** $\gamma$ and **shift** $\beta$ (FiLM)
- $\odot$ is element-wise multiply

So personalization **reweights** the hidden clinical representation instead of only adding a bias.

```
x ──► MLP_x ──► h ──► (γ ⊙ h + β) ──► linear ──► σ ──► P(fall)
                         ▲
e ──► Linear ──► (γ, β) ─┘

Warm start:  x_0 ──► g_φ ──► e_0
```

Same warm-start + online-$e$ protocol as Version A.
"""
)

md("""## 5. Model Code (A + B + shared loss / train step)""")

code(
    '''class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        p = torch.sigmoid(inputs)
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1.0 - p_t) ** self.gamma * ce_loss).mean()


class ConcatPersonalizedANN(nn.Module):
    """Version A: logit = MLP([x ; e])."""
    def __init__(self, num_features, num_train_patients, embed_dim=8,
                 hidden_dim=64, dropout=0.2):
        super().__init__()
        self.embed_dim = embed_dim
        self.patient_embeds = nn.Embedding(num_train_patients, embed_dim)
        nn.init.normal_(self.patient_embeds.weight, mean=0.0, std=0.01)

        self.mlp = nn.Sequential(
            nn.Linear(num_features + embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.warmstart = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x, patient_idx):
        e = self.patient_embeds(patient_idx)
        logits = self.mlp(torch.cat([x, e], dim=-1))
        return logits, e

    def predict_with_embedding(self, x, e):
        if e.dim() == 1:
            e = e.unsqueeze(0)
        return self.mlp(torch.cat([x, e], dim=-1))

    def warm_start_embedding(self, x):
        return self.warmstart(x)


class FiLMPersonalizedANN(nn.Module):
    """Version B: FiLM — e produces (gamma, beta) that modulate MLP_x(x)."""
    def __init__(self, num_features, num_train_patients, embed_dim=8,
                 hidden_dim=64, dropout=0.2):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        self.patient_embeds = nn.Embedding(num_train_patients, embed_dim)
        nn.init.normal_(self.patient_embeds.weight, mean=0.0, std=0.01)

        # Feature encoder MLP_x(x) -> h
        self.feature_mlp = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # FiLM: e -> (gamma, beta), each of size hidden_dim
        self.film = nn.Linear(embed_dim, 2 * hidden_dim)
        # Init near identity modulation: gamma≈1, beta≈0
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        with torch.no_grad():
            self.film.bias[:hidden_dim] = 1.0  # gamma
            # beta already 0

        self.head = nn.Linear(hidden_dim, 1)

        self.warmstart = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def _film_logits(self, x, e):
        h = self.feature_mlp(x)
        gb = self.film(e)
        gamma, beta = gb.chunk(2, dim=-1)
        h_mod = gamma * h + beta
        return self.head(h_mod)

    def forward(self, x, patient_idx):
        e = self.patient_embeds(patient_idx)
        return self._film_logits(x, e), e

    def predict_with_embedding(self, x, e):
        if e.dim() == 1:
            e = e.unsqueeze(0)
        return self._film_logits(x, e)

    def warm_start_embedding(self, x):
        return self.warmstart(x)


def train_epoch(model, X, y, p_idx, optimizer, focal_loss, warm_lambda):
    model.train()
    optimizer.zero_grad()
    logits, e_table = model(X, p_idx)
    loss_cls = focal_loss(logits, y)
    e_pred = model.warm_start_embedding(X)
    loss_warm = F.mse_loss(e_pred, e_table.detach())
    loss = loss_cls + warm_lambda * loss_warm
    loss.backward()
    optimizer.step()
    return loss.item(), loss_cls.item(), loss_warm.item()


MODEL_REGISTRY = {
    'A_concat': ConcatPersonalizedANN,
    'B_film': FiLMPersonalizedANN,
}
print('Models ready:', list(MODEL_REGISTRY.keys()))
'''
)

md(
    r"""## 6. Online Evaluation (warm start) — shared by A and B

For each unseen patient:

1. Freeze all network weights
2. $e \leftarrow g_\phi(x_0)$ from the first visit
3. For each visit $t$: predict with current $e$; if $t \ge 1$, score it; then one SGD step on $e$ only
"""
)

code(
    '''def evaluate_online_warmstart(model, eval_df, X_eval_np, y_eval_np, eval_patnos,
                              online_lr, loss_fn, return_details=False):
    """Online personalization with e_0 = g_phi(x_0). Returns macro-F1."""
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    all_preds, all_labels, all_probs = [], [], []

    for pid in eval_patnos:
        mask = eval_df['PATNO'] == pid
        X_patient = torch.tensor(X_eval_np[mask.values], dtype=torch.float32, device=device)
        y_patient = torch.tensor(y_eval_np[mask.values], dtype=torch.float32, device=device)
        n_visits = X_patient.shape[0]

        with torch.no_grad():
            e = model.warm_start_embedding(X_patient[0:1]).detach().clone()
        e = nn.Parameter(e)
        opt = torch.optim.SGD([e], lr=online_lr)

        for v in range(n_visits):
            x_v = X_patient[v].unsqueeze(0)
            y_v = y_patient[v].unsqueeze(0)
            logits = model.predict_with_embedding(x_v, e)

            if v >= 1:
                prob = torch.sigmoid(logits).item()
                all_preds.append(1 if prob >= 0.5 else 0)
                all_labels.append(int(y_v.item()))
                all_probs.append(prob)

            loss = loss_fn(logits, y_v)
            opt.zero_grad()
            loss.backward()
            opt.step()

    for param in model.parameters():
        param.requires_grad = True

    if not all_labels:
        return 0.0 if not return_details else (0.0, [], [], [])

    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    if return_details:
        return macro_f1, all_labels, all_preds, all_probs
    return macro_f1
'''
)

md(
    r"""## 7. Optuna Bake-off: Version A vs Version B

We run one Optuna study that also chooses the architecture (`A_concat` vs `B_film`). Validation metric = macro-F1 under warm-start online evaluation.
"""
)

code(
    """def objective(trial):
    version = trial.suggest_categorical('version', ['A_concat', 'B_film'])
    embed_dim = trial.suggest_categorical('embed_dim', [4, 8, 16])
    hidden_dim = trial.suggest_categorical('hidden_dim', [32, 64, 128])
    dropout = trial.suggest_float('dropout', 0.1, 0.4)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    online_lr = trial.suggest_float('online_lr', 1e-3, 1e-1, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
    epochs = trial.suggest_int('epochs', 40, 200, step=20)
    warm_lambda = trial.suggest_float('warm_lambda', 0.01, 1.0, log=True)
    gamma = trial.suggest_float('gamma', 0.5, 3.0)
    alpha = trial.suggest_float('alpha', 0.5, 0.9)

    ModelCls = MODEL_REGISTRY[version]
    criterion = BinaryFocalLoss(alpha=alpha, gamma=gamma)
    model = ModelCls(
        X_train_np.shape[1], num_train_patients,
        embed_dim=embed_dim, hidden_dim=hidden_dim, dropout=dropout
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(epochs):
        train_epoch(model, X_train_t, y_train_t, p_train_t, optimizer, criterion, warm_lambda)

    return evaluate_online_warmstart(
        model, val_df, X_val_np, y_val_np, val_patnos, online_lr, criterion
    )


study = optuna.create_study(direction='maximize')
optuna.logging.set_verbosity(optuna.logging.WARNING)
print('HPO bake-off: A_concat vs B_film ...')
study.optimize(objective, n_trials=24, show_progress_bar=True)

print('\\nBest Validation Macro F1:', study.best_value)
print('Best Params:', study.best_params)

# Per-version best (for the comparison table)
trials_df = study.trials_dataframe()
if 'params_version' in trials_df.columns:
    summary = (
        trials_df.groupby('params_version')['value']
        .agg(['max', 'mean', 'count'])
        .rename(columns={'max': 'best_val_macro_f1', 'mean': 'mean_val_macro_f1', 'count': 'n_trials'})
    )
    print('\\nValidation summary by version:')
    display(summary)
"""
)

md(
    """## 8. Final Model on Train+Val → Test

Refit imputation on train+val, retrain the **winning** architecture with best hyperparameters, evaluate on test with warm-start online adaptation.
"""
)

code(
    """best = study.best_params
winner = best['version']
print(f'Winner architecture: {winner}')

final_prep = pp.prepare_final_train_val(raw, train_patnos, val_patnos, test_patnos)
fit_df = final_prep['fit_df']
test_df_final = final_prep['test_df']

FEATURE_COLS_FINAL = pp.feature_columns(fit_df)
pre_final, FEATURE_COLS_FINAL, _, _ = pp.build_preprocessor(fit_df, FEATURE_COLS_FINAL)

X_fit_np = pre_final.fit_transform(fit_df[FEATURE_COLS_FINAL]).astype(np.float32)
X_test_np = pre_final.transform(test_df_final[FEATURE_COLS_FINAL]).astype(np.float32)
y_fit_np = fit_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_test_np = test_df_final[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)

le_fit = LabelEncoder()
patno_fit_enc = le_fit.fit_transform(fit_df['PATNO'].values)
num_fit_patients = len(le_fit.classes_)
test_patnos_final = test_df_final['PATNO'].unique().tolist()

X_fit_t = torch.tensor(X_fit_np, dtype=torch.float32, device=device)
y_fit_t = torch.tensor(y_fit_np, dtype=torch.float32, device=device)
p_fit_t = torch.tensor(patno_fit_enc, dtype=torch.long, device=device)

print(f'Final fit: {len(fit_df)} rows, {num_fit_patients} patients')
print(f'Test: {len(test_df_final)} rows, {len(test_patnos_final)} patients')

ModelCls = MODEL_REGISTRY[winner]
final_criterion = BinaryFocalLoss(alpha=best['alpha'], gamma=best['gamma'])
final_model = ModelCls(
    X_fit_np.shape[1], num_fit_patients,
    embed_dim=best['embed_dim'],
    hidden_dim=best['hidden_dim'],
    dropout=best['dropout'],
).to(device)
final_optimizer = torch.optim.Adam(
    final_model.parameters(), lr=best['lr'], weight_decay=best['weight_decay']
)

history = {'total': [], 'cls': [], 'warm': []}
for epoch in range(best['epochs']):
    total, cls, warm = train_epoch(
        final_model, X_fit_t, y_fit_t, p_fit_t,
        final_optimizer, final_criterion, best['warm_lambda']
    )
    history['total'].append(total)
    history['cls'].append(cls)
    history['warm'].append(warm)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history['total'], label='Total')
ax[0].plot(history['cls'], label='Focal (cls)')
ax[0].set_title(f'Training Loss ({winner})')
ax[0].set_xlabel('Epoch')
ax[0].legend()
ax[0].grid(True)
ax[1].plot(history['warm'], color='orange', label='Warm-start MSE')
ax[1].set_title('Warm-start Alignment')
ax[1].set_xlabel('Epoch')
ax[1].legend()
ax[1].grid(True)
plt.tight_layout()
plt.show()

macro_f1, all_labels, all_preds, all_probs = evaluate_online_warmstart(
    final_model, test_df_final, X_test_np, y_test_np, test_patnos_final,
    best['online_lr'], final_criterion, return_details=True
)

print(f'\\n=== FINAL TEST (ROW 2+, WARM-START) — Winner: {winner} ===')
print(classification_report(all_labels, all_preds, target_names=['No Fall', 'Fall']))
binary_f1 = f1_score(all_labels, all_preds, average='binary')
auc = roc_auc_score(all_labels, all_probs)
print(f'Macro F1 : {macro_f1:.4f}')
print(f'Binary F1: {binary_f1:.4f}')
print(f'ROC-AUC  : {auc:.4f}')

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    all_labels, all_preds,
    display_labels=['No Fall', 'Fall'],
    cmap='Blues', normalize='true', ax=ax
)
ax.set_title(f'{winner}: Normalized CM')
plt.show()
"""
)

md(
    """## 9. Optional: Train Both Final Models for Side-by-Side Test Comparison

The bake-off above picks one winner via validation. This cell **also** fits Version A and Version B on train+val with the best hyperparams *found for that version* (or shared defaults from the global best), so you can report both test numbers.
"""
)

code(
    """def best_params_for_version(study, version, fallback):
    matched = [t for t in study.trials if t.value is not None and t.params.get('version') == version]
    if not matched:
        params = dict(fallback)
        params['version'] = version
        return params
    best_t = max(matched, key=lambda t: t.value)
    return dict(best_t.params)


def fit_and_eval_version(version, params):
    ModelCls = MODEL_REGISTRY[version]
    criterion = BinaryFocalLoss(alpha=params['alpha'], gamma=params['gamma'])
    model = ModelCls(
        X_fit_np.shape[1], num_fit_patients,
        embed_dim=params['embed_dim'],
        hidden_dim=params['hidden_dim'],
        dropout=params['dropout'],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])

    for epoch in range(params['epochs']):
        train_epoch(model, X_fit_t, y_fit_t, p_fit_t, optimizer, criterion, params['warm_lambda'])

    macro_f1, labels, preds, probs = evaluate_online_warmstart(
        model, test_df_final, X_test_np, y_test_np, test_patnos_final,
        params['online_lr'], criterion, return_details=True
    )
    return {
        'version': version,
        'macro_f1': macro_f1,
        'binary_f1': f1_score(labels, preds, average='binary'),
        'roc_auc': roc_auc_score(labels, probs),
        'params': params,
    }


results = []
for version in ['A_concat', 'B_film']:
    params = best_params_for_version(study, version, best)
    print(f'\\n--- Fitting {version} ---')
    print('Params:', {k: params[k] for k in params if k != 'version'})
    res = fit_and_eval_version(version, params)
    results.append(res)
    print(f"Test Macro F1={res['macro_f1']:.4f} | Binary F1={res['binary_f1']:.4f} | AUC={res['roc_auc']:.4f}")

compare_df = pd.DataFrame(results)[['version', 'macro_f1', 'binary_f1', 'roc_auc']]
print('\\n=== Side-by-side TEST comparison ===')
display(compare_df.sort_values('macro_f1', ascending=False))
"""
)

md(
    r"""## 10. Quick reference

**Additive (old):** $\hat{y}=\sigma(f(x)+Ue)$ — $e$ only shifts risk.

**Version A (Concat-MLP):**
$$\hat{y}_t = \sigma\big(\mathrm{MLP}_\theta([x_t; e_{p,t}])\big)$$

**Version B (FiLM):**
$$h=\mathrm{MLP}_x(x),\quad (\gamma,\beta)=W_e e,\quad \hat{y}=\sigma\big(w^\top(\gamma\odot h+\beta)+b\big)$$

**Warm start + online (both):**
$$e_{p,0}=g_\phi(x_0),\quad e \leftarrow e - \eta\nabla_e\mathcal{L}_{\mathrm{focal}}$$

**Compare against:** notebook `05` (static ML) and `06` (linear $Wx + Ue$ with zero init).
"""
)

out = Path(
    "/Users/rafsan_temp/Library/CloudStorage/OneDrive-SeattleUniversity/SU Projects/"
    "PD Fall Detection/Mobility_Decline_Risk_Prediction_For_PD_Patients-main/"
    "Pipeline/notebooks/09_Personalized_ANN_WarmStart.ipynb"
)
out.write_text(json.dumps(nb, indent=2))
print(f"Wrote {out.name} with {len(nb['cells'])} cells")
