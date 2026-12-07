#!/usr/bin/env python3
"""Generate all notebooks for Pipeline_Personalization_Eval."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "notebooks"
OUT.mkdir(parents=True, exist_ok=True)


def nb_write(name: str, cells: list) -> None:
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
        "cells": cells,
    }
    (OUT / name).write_text(json.dumps(nb, indent=2))
    print(f"wrote {name} ({len(cells)} cells)")


def md(s: str):
    lines = s.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(s: str):
    lines = s.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": lines,
    }


SETUP = """import sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path

ROOT = Path('..').resolve()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import preprocess as pp
import eval_utils as eu

eu.ensure_dirs()
SEED = 42
np.random.seed(SEED)
print('ROOT:', ROOT)
"""


def row2_helper():
    return '''
def row2_align(df, y_score):
    d = df.sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)
    s = np.asarray(y_score)
    keep = d.groupby('PATNO').cumcount() >= 1
    return d.loc[keep].reset_index(drop=True), s[keep.values]
'''


# ---------------------------------------------------------------------------
# 01
# ---------------------------------------------------------------------------
nb_write(
    "01_Dataset_With_PartII.ipynb",
    [
        md(
            """# 01 Dataset with UPDRS Part II

Build the table used by the rest of this pipeline:

1. Load prospective `Longitudinal_Final_Data_V3.csv`
2. Merge **MDS-UPDRS Part II** (walk / freeze / rise / turn / total)
3. Save `../data/V3_with_PartII.csv`

Goal of this folder: test whether **personalization** improves fall **prediction and recall**.
"""
        ),
        code(SETUP),
        code(
            """V3_PATH = ROOT.parent / 'Pipeline' / 'data' / 'Longitudinal_Final_Data_V3.csv'
PART2_PATH = ROOT.parent / 'Data' / 'download' / 'MDS_UPDRS_Part_II__Patient_Questionnaire_01Jul2026.csv'
OUT_PATH = eu.DATA_DIR / 'V3_with_PartII.csv'

df = pd.read_csv(V3_PATH)
print('Base V3:', df.shape, 'patients', df['PATNO'].nunique())

df2 = pp.merge_updrs_part2(df, str(PART2_PATH))
part2_cols = list(pp.PART2_RENAME.values())
print('Part II missingness:')
print(df2[part2_cols].isna().mean().round(3))

df2.to_csv(OUT_PATH, index=False)
print('Saved', OUT_PATH)
"""
        ),
        md("## Part II vs target (EDA only)"),
        code(
            """from scipy.stats import pointbiserialr
d = df2.dropna(subset=['UPDRS_II_Total', 'Falls in next 12 months'])
for c in part2_cols:
    r, pval = pointbiserialr(d['Falls in next 12 months'], d[c])
    print(f'{c:20s}  r={r:+.3f}  p={pval:.2e}')
"""
        ),
    ],
)


# ---------------------------------------------------------------------------
# 02 Static
# ---------------------------------------------------------------------------
nb_write(
    "02_Static_Threshold_Recall.ipynb",
    [
        md(
            """# 02 Static Models — Threshold Tuning for Fall Recall

Non-personalized baselines on the Part-II dataset.

- Fit on train, **tune threshold on val** to maximize Fall recall with precision ≥ 0.35
- Refit on train+val, evaluate on test (row 2+)
- Also report default threshold 0.5
- Save metrics + predictions under `../results/`
"""
        ),
        code(
            SETUP
            + """
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
"""
            + row2_helper()
        ),
        code(
            """raw = pp.load_raw_v3(str(eu.DATA_DIR / 'V3_with_PartII.csv'))
splits = pp.prepare_splits(raw, with_val=True, seed=SEED)
train_df, val_df, test_df = splits['train_df'], splits['val_df'], splits['test_df']
pp.print_split_summary(splits, with_val=True)

train_patnos = train_df['PATNO'].unique()
val_patnos = val_df['PATNO'].unique()
test_patnos = test_df['PATNO'].unique()
final = pp.prepare_final_train_val(raw, train_patnos, val_patnos, test_patnos)
fit_df, test_df_f = final['fit_df'], final['test_df']

feat_cols = pp.feature_columns(train_df)
pre, feat_cols, _, _ = pp.build_preprocessor(train_df, feat_cols)
X_tr = pre.fit_transform(train_df[feat_cols])
X_va = pre.transform(val_df[feat_cols])
y_tr = train_df[pp.TARGET_COL].values
y_va = val_df[pp.TARGET_COL].values

pre_f, feat_f, _, _ = pp.build_preprocessor(fit_df, pp.feature_columns(fit_df))
X_fit = pre_f.fit_transform(fit_df[feat_f])
X_te = pre_f.transform(test_df_f[feat_f])
y_fit = fit_df[pp.TARGET_COL].values
print('n_features', len(feat_f))
"""
        ),
        code(
            """models = {
    'logreg': LogisticRegression(max_iter=5000, class_weight='balanced', solver='saga', random_state=SEED),
    'xgb': XGBClassifier(
        random_state=SEED, eval_metric='logloss',
        scale_pos_weight=float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)),
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    ),
    'extratrees': ExtraTreesClassifier(
        n_estimators=400, class_weight='balanced', random_state=SEED, max_depth=12
    ),
    'svc': SVC(probability=True, class_weight='balanced', random_state=SEED, C=1.0, kernel='rbf'),
}

metrics_path = eu.RESULTS_DIR / 'metrics_02_static.csv'
if metrics_path.exists():
    metrics_path.unlink()

for name, model in models.items():
    print('\\n===', name, '===')
    model.fit(X_tr, y_tr)
    va_score = model.predict_proba(X_va)[:, 1]
    va_df2, va_s2 = row2_align(val_df, va_score)
    thr, tun = eu.tune_threshold_for_recall(va_df2[pp.TARGET_COL].values, va_s2, min_precision=0.35)
    print(f'Val-tuned thr={thr:.3f}  recall={tun["fall_recall"]:.3f}  prec={tun["fall_precision"]:.3f}')

    model.fit(X_fit, y_fit)
    te_score = model.predict_proba(X_te)[:, 1]
    te_df2, te_s2 = row2_align(test_df_f, te_score)
    y2 = te_df2[pp.TARGET_COL].values

    for mode, t in [('thr_0.50', 0.5), ('thr_recall_tuned', thr)]:
        m = eu.metrics_at_threshold(y2, te_s2, t)
        eu.save_result_row(metrics_path, dict(
            model=f'static_{name}', variant='part2_features', subgroup='all',
            threshold_mode=mode, **m
        ))
        print(f'  TEST {mode}: recall={m["fall_recall"]:.3f} prec={m["fall_precision"]:.3f} '
              f'macroF1={m["macro_f1"]:.3f} AUC={m["roc_auc"]:.3f}')

    out = te_df2[['PATNO', 'VISIT_NUM', 'Falls in past 12 months', pp.TARGET_COL]].copy()
    out['y_score'] = te_s2
    out['y_pred_0.5'] = (te_s2 >= 0.5).astype(int)
    out['y_pred_tuned'] = (te_s2 >= thr).astype(int)
    out['threshold_tuned'] = thr
    out['model'] = f'static_{name}'
    eu.save_predictions(eu.RESULTS_DIR / f'preds_02_static_{name}.csv', out)

# Naive heuristic
naive_pred, naive_score = eu.naive_past_falls_scores(te_df2)
m = eu.classification_metrics(y2, naive_pred, naive_score)
m['threshold'] = 0.5
for mode in ['thr_0.50', 'thr_recall_tuned']:
    eu.save_result_row(metrics_path, dict(
        model='naive_past_falls', variant='heuristic', subgroup='all',
        threshold_mode=mode, **m
    ))

print('\\nDone ->', metrics_path)
display(pd.read_csv(metrics_path).sort_values(['threshold_mode', 'fall_recall'], ascending=[True, False]))
"""
        ),
    ],
)


# ---------------------------------------------------------------------------
# 03 Personalized
# ---------------------------------------------------------------------------
nb_write(
    "03_Personalized_Threshold_Recall.ipynb",
    [
        md(
            r"""# 03 Personalized Models — Online Adaptation + Recall Thresholds

Personalized arms (same Part-II data / splits as notebook 02):

1. **Linear personalization** (like Pipeline notebook 06): $\hat{y}=\sigma(Wx + Ue)$
2. **Concat-MLP personalization** (like notebook 09A): $\hat{y}=\sigma(\mathrm{MLP}([x;e]))$

Test protocol: warm-start $e_0=g_\phi(x_0)$ + online SGD on $e$ only.  
Threshold for Fall recall tuned on **validation** online scores, then applied on test.
"""
        ),
        code(
            SETUP
            + """
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder

torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device', device)
"""
            + row2_helper()
        ),
        code(
            '''class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        p = torch.sigmoid(inputs)
        ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = p * targets + (1 - p) * (1 - targets)
        a_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (a_t * (1 - p_t) ** self.gamma * ce).mean()


class LinearPersonalized(nn.Module):
    def __init__(self, n_features, n_patients, embed_dim=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.W = nn.Linear(n_features, 1)
        self.patient_embeds = nn.Embedding(n_patients, embed_dim)
        nn.init.normal_(self.patient_embeds.weight, std=0.01)
        self.U = nn.Linear(embed_dim, 1, bias=False)
        self.warmstart = nn.Sequential(
            nn.Linear(n_features, 64), nn.ReLU(), nn.Linear(64, embed_dim)
        )

    def forward(self, x, idx):
        e = self.patient_embeds(idx)
        return self.W(x) + self.U(e), e

    def predict_with_embedding(self, x, e):
        return self.W(x) + self.U(e)

    def warm_start_embedding(self, x):
        return self.warmstart(x)


class ConcatPersonalized(nn.Module):
    def __init__(self, n_features, n_patients, embed_dim=8, hidden=64, dropout=0.2):
        super().__init__()
        self.embed_dim = embed_dim
        self.patient_embeds = nn.Embedding(n_patients, embed_dim)
        nn.init.normal_(self.patient_embeds.weight, std=0.01)
        self.mlp = nn.Sequential(
            nn.Linear(n_features + embed_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.warmstart = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, embed_dim)
        )

    def forward(self, x, idx):
        e = self.patient_embeds(idx)
        return self.mlp(torch.cat([x, e], dim=-1)), e

    def predict_with_embedding(self, x, e):
        if e.dim() == 1:
            e = e.unsqueeze(0)
        return self.mlp(torch.cat([x, e], dim=-1))

    def warm_start_embedding(self, x):
        return self.warmstart(x)


def train_personalized(model, X, y, p_idx, epochs=80, lr=1e-3, wd=1e-4, warm_lambda=0.1):
    crit = BinaryFocalLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        logits, e_tab = model(X, p_idx)
        loss = crit(logits, y) + warm_lambda * F.mse_loss(model.warm_start_embedding(X), e_tab.detach())
        loss.backward()
        opt.step()
        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(f'  epoch {ep}/{epochs} loss={loss.item():.4f}', flush=True)
    return crit


def online_scores(model, df, X_np, y_np, patnos, online_lr, loss_fn):
    """Return row-2+ frame + probability scores under warm-start online e updates."""
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    rows = []
    scores = []
    df = df.sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)
    # index map
    idx_map = {}
    for i, pid in enumerate(df['PATNO'].to_numpy()):
        idx_map.setdefault(pid, []).append(i)
    idx_map = {k: np.asarray(v) for k, v in idx_map.items()}

    for pid in patnos:
        ix = idx_map[pid]
        Xp = torch.tensor(X_np[ix], dtype=torch.float32, device=device)
        yp = torch.tensor(y_np[ix], dtype=torch.float32, device=device)
        with torch.no_grad():
            e = model.warm_start_embedding(Xp[0:1]).detach().clone()
        e = nn.Parameter(e)
        opt = torch.optim.SGD([e], lr=online_lr)
        for v in range(Xp.shape[0]):
            logits = model.predict_with_embedding(Xp[v:v+1], e)
            prob = torch.sigmoid(logits).item()
            if v >= 1:
                rows.append(ix[v])
                scores.append(prob)
            loss = loss_fn(logits, yp[v:v+1])
            opt.zero_grad()
            loss.backward()
            opt.step()

    for p in model.parameters():
        p.requires_grad = True

    out_df = df.iloc[rows].reset_index(drop=True)
    return out_df, np.asarray(scores, dtype=float)
'''
        ),
        code(
            """raw = pp.load_raw_v3(str(eu.DATA_DIR / 'V3_with_PartII.csv'))
splits = pp.prepare_splits(raw, with_val=True, seed=SEED)
train_df, val_df, test_df = splits['train_df'], splits['val_df'], splits['test_df']
train_patnos = train_df['PATNO'].unique().tolist()
val_patnos = val_df['PATNO'].unique().tolist()
test_patnos = test_df['PATNO'].unique().tolist()

# HPO-free fixed hyperparams (fast, comparable)
EMBED_DIM, HIDDEN, EPOCHS = 8, 64, 80
LR, WD, WARM_LMB, ONLINE_LR = 1e-3, 1e-4, 0.1, 0.05

feat_cols = pp.feature_columns(train_df)
pre, feat_cols, _, _ = pp.build_preprocessor(train_df, feat_cols)
X_tr = pre.fit_transform(train_df[feat_cols]).astype(np.float32)
X_va = pre.transform(val_df[feat_cols]).astype(np.float32)
y_tr = train_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_va = val_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)
le_tr = LabelEncoder()
p_tr = le_tr.fit_transform(train_df['PATNO'].values)

final = pp.prepare_final_train_val(raw, train_patnos, val_patnos, test_patnos)
fit_df, test_df_f = final['fit_df'], final['test_df']
pre_f, feat_f, _, _ = pp.build_preprocessor(fit_df, pp.feature_columns(fit_df))
X_fit = pre_f.fit_transform(fit_df[feat_f]).astype(np.float32)
X_te = pre_f.transform(test_df_f[feat_f]).astype(np.float32)
y_fit = fit_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)
y_te = test_df_f[pp.TARGET_COL].values.astype(np.float32).reshape(-1, 1)
le_f = LabelEncoder()
p_fit = le_f.fit_transform(fit_df['PATNO'].values)
test_patnos_f = test_df_f['PATNO'].unique().tolist()
print('features', len(feat_f), 'fit patients', len(le_f.classes_))
"""
        ),
        code(
            """metrics_path = eu.RESULTS_DIR / 'metrics_03_personalized.csv'
if metrics_path.exists():
    metrics_path.unlink()

specs = {
    'pers_linear': lambda n_pat: LinearPersonalized(X_tr.shape[1], n_pat, EMBED_DIM),
    'pers_concat': lambda n_pat: ConcatPersonalized(X_tr.shape[1], n_pat, EMBED_DIM, HIDDEN),
}

for name, ctor in specs.items():
    print('\\n========', name, '========')
    # train on train, online-score val -> tune threshold
    model = ctor(len(le_tr.classes_)).to(device)
    Xt = torch.tensor(X_tr, device=device)
    yt = torch.tensor(y_tr, device=device)
    pt = torch.tensor(p_tr, dtype=torch.long, device=device)
    crit = train_personalized(model, Xt, yt, pt, EPOCHS, LR, WD, WARM_LMB)

    va_df2, va_s = online_scores(
        model, val_df, X_va, y_va, val_patnos, ONLINE_LR, crit
    )
    thr, tun = eu.tune_threshold_for_recall(va_df2[pp.TARGET_COL].values, va_s, min_precision=0.35)
    print(f'Val-tuned thr={thr:.3f} recall={tun["fall_recall"]:.3f} prec={tun["fall_precision"]:.3f}')

    # refit on train+val, test
    model_f = ctor(len(le_f.classes_)).to(device)
    # rebuild ctor with correct feature dim for fit
    if name == 'pers_linear':
        model_f = LinearPersonalized(X_fit.shape[1], len(le_f.classes_), EMBED_DIM).to(device)
    else:
        model_f = ConcatPersonalized(X_fit.shape[1], len(le_f.classes_), EMBED_DIM, HIDDEN).to(device)

    crit_f = train_personalized(
        model_f,
        torch.tensor(X_fit, device=device),
        torch.tensor(y_fit, device=device),
        torch.tensor(p_fit, dtype=torch.long, device=device),
        EPOCHS, LR, WD, WARM_LMB,
    )
    te_df2, te_s = online_scores(
        model_f, test_df_f, X_te, y_te, test_patnos_f, ONLINE_LR, crit_f
    )
    y2 = te_df2[pp.TARGET_COL].values

    for mode, t in [('thr_0.50', 0.5), ('thr_recall_tuned', thr)]:
        m = eu.metrics_at_threshold(y2, te_s, t)
        eu.save_result_row(metrics_path, dict(
            model=name, variant='part2_warm_online', subgroup='all',
            threshold_mode=mode, **m
        ))
        print(f'  TEST {mode}: recall={m["fall_recall"]:.3f} prec={m["fall_precision"]:.3f} '
              f'macroF1={m["macro_f1"]:.3f} AUC={m["roc_auc"]:.3f}')

    out = te_df2[['PATNO', 'VISIT_NUM', 'Falls in past 12 months', pp.TARGET_COL]].copy()
    out['y_score'] = te_s
    out['y_pred_0.5'] = (te_s >= 0.5).astype(int)
    out['y_pred_tuned'] = (te_s >= thr).astype(int)
    out['threshold_tuned'] = thr
    out['model'] = name
    eu.save_predictions(eu.RESULTS_DIR / f'preds_03_{name}.csv', out)

print('\\nDone ->', metrics_path)
display(pd.read_csv(metrics_path))
"""
        ),
    ],
)


# ---------------------------------------------------------------------------
# 04 Subgroups
# ---------------------------------------------------------------------------
nb_write(
    "04_Subgroup_PastFalls.ipynb",
    [
        md(
            """# 04 Subgroup Evaluation — Prior Falls vs No Prior Falls

Personalization should matter most when **past falls are absent** (naive heuristic is weak).

This notebook reloads saved test predictions from notebooks 02–03 and recomputes metrics on:

- `all`
- `no_prior_falls` (past falls $< 1$)
- `prior_falls` (past falls $\\ge 1$)
"""
        ),
        code(SETUP),
        code(
            """pred_files = sorted(eu.RESULTS_DIR.glob('preds_02_*.csv')) + sorted(eu.RESULTS_DIR.glob('preds_03_*.csv'))
assert pred_files, 'Run notebooks 02 and 03 first so prediction CSVs exist.'
print('Found', len(pred_files), 'prediction files')

metrics_path = eu.RESULTS_DIR / 'metrics_04_subgroups.csv'
if metrics_path.exists():
    metrics_path.unlink()

rows = []
for fp in pred_files:
    df = pd.read_csv(fp)
    model = df['model'].iloc[0]
    thr = float(df['threshold_tuned'].iloc[0])
    y = df[pp.TARGET_COL].values
    score = df['y_score'].values
    masks = eu.subgroup_masks(df)

    for subgroup, mask in masks.items():
        if mask.sum() < 5:
            continue
        for mode, t in [('thr_0.50', 0.5), ('thr_recall_tuned', thr)]:
            m = eu.metrics_at_threshold(y[mask], score[mask], t)
            row = dict(
                model=model, variant='from_preds', subgroup=subgroup,
                threshold_mode=mode, n=int(mask.sum()), **m
            )
            eu.save_result_row(metrics_path, row)
            rows.append(row)

res = pd.DataFrame(rows)
print('Saved', metrics_path)
# Focus view: recall-tuned, Fall recall by subgroup
view = res[res['threshold_mode'] == 'thr_recall_tuned'][
    ['model', 'subgroup', 'n', 'fall_recall', 'fall_precision', 'macro_f1', 'roc_auc']
].sort_values(['subgroup', 'fall_recall'], ascending=[True, False])
display(view)
"""
        ),
        code(
            """# Bar chart: Fall recall by model within each subgroup (recall-tuned)
plot_df = res[res['threshold_mode'] == 'thr_recall_tuned'].copy()
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, sg in zip(axes, ['all', 'no_prior_falls', 'prior_falls']):
    sub = plot_df[plot_df['subgroup'] == sg].sort_values('fall_recall')
    ax.barh(sub['model'], sub['fall_recall'], color='#42a5f5')
    ax.set_title(sg)
    ax.set_xlabel('Fall recall')
    ax.set_xlim(0, 1)
    ax.grid(axis='x', alpha=0.3)
plt.suptitle('Fall recall by subgroup (recall-tuned threshold)')
plt.tight_layout()
plt.show()
"""
        ),
    ],
)


# ---------------------------------------------------------------------------
# 05 History-aware
# ---------------------------------------------------------------------------
nb_write(
    "05_History_Aware_Models.ipynb",
    [
        md(
            r"""# 05 History-Aware Static vs Personalized

Add short within-patient history features:

- previous clinical values (`prev_*`)
- previous fall label (`prev_fall_label`)

Then compare:

| Arm | Model |
|-----|--------|
| Static + history | Logistic Regression (threshold-tuned) |
| Personalized + history | Concat-MLP + warm online $e$ (threshold-tuned) |

If static+history ≈ personalized+history, personalization is not adding value beyond explicit history.
"""
        ),
        code(
            SETUP
            + """
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

torch.manual_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
"""
        ),
        code(
            """# Reuse model classes by minimal redefinition (self-contained notebook)
class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma
    def forward(self, inputs, targets):
        p = torch.sigmoid(inputs)
        ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        p_t = p * targets + (1 - p) * (1 - targets)
        a_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (a_t * (1 - p_t) ** self.gamma * ce).mean()

class ConcatPersonalized(nn.Module):
    def __init__(self, n_features, n_patients, embed_dim=8, hidden=64, dropout=0.2):
        super().__init__()
        self.embed_dim = embed_dim
        self.patient_embeds = nn.Embedding(n_patients, embed_dim)
        nn.init.normal_(self.patient_embeds.weight, std=0.01)
        self.mlp = nn.Sequential(
            nn.Linear(n_features + embed_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.warmstart = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, embed_dim)
        )
    def forward(self, x, idx):
        e = self.patient_embeds(idx)
        return self.mlp(torch.cat([x, e], -1)), e
    def predict_with_embedding(self, x, e):
        if e.dim()==1: e=e.unsqueeze(0)
        return self.mlp(torch.cat([x, e], -1))
    def warm_start_embedding(self, x):
        return self.warmstart(x)

def train_personalized(model, X, y, p_idx, epochs=80, lr=1e-3, wd=1e-4, warm_lambda=0.1):
    crit = BinaryFocalLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for ep in range(1, epochs+1):
        opt.zero_grad()
        logits, e = model(X, p_idx)
        loss = crit(logits, y) + warm_lambda * F.mse_loss(model.warm_start_embedding(X), e.detach())
        loss.backward(); opt.step()
        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(f'  epoch {ep}/{epochs} loss={loss.item():.4f}', flush=True)
    return crit

def online_scores(model, df, X_np, y_np, patnos, online_lr, loss_fn):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    rows, scores = [], []
    df = df.sort_values(['PATNO','VISIT_NUM']).reset_index(drop=True)
    idx_map = {}
    for i, pid in enumerate(df['PATNO'].to_numpy()):
        idx_map.setdefault(pid, []).append(i)
    idx_map = {k: np.asarray(v) for k,v in idx_map.items()}
    for pid in patnos:
        ix = idx_map[pid]
        Xp = torch.tensor(X_np[ix], dtype=torch.float32, device=device)
        yp = torch.tensor(y_np[ix], dtype=torch.float32, device=device)
        with torch.no_grad():
            e = model.warm_start_embedding(Xp[0:1]).detach().clone()
        e = nn.Parameter(e)
        opt = torch.optim.SGD([e], lr=online_lr)
        for v in range(Xp.shape[0]):
            logits = model.predict_with_embedding(Xp[v:v+1], e)
            if v >= 1:
                rows.append(ix[v]); scores.append(torch.sigmoid(logits).item())
            loss = loss_fn(logits, yp[v:v+1])
            opt.zero_grad(); loss.backward(); opt.step()
    for p in model.parameters():
        p.requires_grad = True
    return df.iloc[rows].reset_index(drop=True), np.asarray(scores)

def row2_align(df, y_score):
    d = df.sort_values(['PATNO','VISIT_NUM']).reset_index(drop=True)
    s = np.asarray(y_score)
    keep = d.groupby('PATNO').cumcount() >= 1
    return d.loc[keep].reset_index(drop=True), s[keep.values]
"""
        ),
        code(
            """raw = pp.load_raw_v3(str(eu.DATA_DIR / 'V3_with_PartII.csv'))
# add history on raw BEFORE impute/split? Must be after impute within each split to avoid leakage of fill stats,
# but lag features are within-patient so OK after impute per split.
splits = pp.prepare_splits(raw, with_val=True, seed=SEED)
train_df = pp.add_history_features(splits['train_df'])
val_df = pp.add_history_features(splits['val_df'])
test_df = pp.add_history_features(splits['test_df'])

train_patnos = train_df['PATNO'].unique().tolist()
val_patnos = val_df['PATNO'].unique().tolist()
test_patnos = test_df['PATNO'].unique().tolist()

final = pp.prepare_final_train_val(raw, train_patnos, val_patnos, test_patnos)
fit_df = pp.add_history_features(final['fit_df'])
test_df_f = pp.add_history_features(final['test_df'])

feat_cols = pp.feature_columns(train_df)
pre, feat_cols, _, _ = pp.build_preprocessor(train_df, feat_cols)
X_tr = pre.fit_transform(train_df[feat_cols])
X_va = pre.transform(val_df[feat_cols])
y_tr = train_df[pp.TARGET_COL].values
y_va = val_df[pp.TARGET_COL].values

pre_f, feat_f, _, _ = pp.build_preprocessor(fit_df, pp.feature_columns(fit_df))
X_fit = pre_f.fit_transform(fit_df[feat_f]).astype(np.float32)
X_te = pre_f.transform(test_df_f[feat_f]).astype(np.float32)
y_fit = fit_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1,1)
y_te = test_df_f[pp.TARGET_COL].values.astype(np.float32).reshape(-1,1)
print('features with history:', len(feat_f))
"""
        ),
        code(
            """metrics_path = eu.RESULTS_DIR / 'metrics_05_history.csv'
if metrics_path.exists():
    metrics_path.unlink()

# ---- Static LR + history ----
print('=== static_logreg_history ===')
lr = LogisticRegression(max_iter=5000, class_weight='balanced', solver='saga', random_state=SEED)
lr.fit(X_tr, y_tr)
va_s = lr.predict_proba(X_va)[:,1]
va_df2, va_s2 = row2_align(val_df, va_s)
thr, _ = eu.tune_threshold_for_recall(va_df2[pp.TARGET_COL].values, va_s2, min_precision=0.35)

lr.fit(pre_f.fit_transform(fit_df[feat_f]), fit_df[pp.TARGET_COL].values)
# careful: pre_f already fit above — refit consistently
pre_f, feat_f, _, _ = pp.build_preprocessor(fit_df, pp.feature_columns(fit_df))
X_fit = pre_f.fit_transform(fit_df[feat_f]).astype(np.float32)
X_te = pre_f.transform(test_df_f[feat_f]).astype(np.float32)
lr.fit(X_fit, fit_df[pp.TARGET_COL].values)
te_s = lr.predict_proba(X_te)[:,1]
te_df2, te_s2 = row2_align(test_df_f, te_s)
y2 = te_df2[pp.TARGET_COL].values
for mode, t in [('thr_0.50', 0.5), ('thr_recall_tuned', thr)]:
    m = eu.metrics_at_threshold(y2, te_s2, t)
    eu.save_result_row(metrics_path, dict(
        model='static_logreg', variant='history_features', subgroup='all',
        threshold_mode=mode, **m
    ))
    print(mode, {k: round(m[k],3) for k in ['fall_recall','fall_precision','macro_f1','roc_auc']})

out = te_df2[['PATNO','VISIT_NUM','Falls in past 12 months', pp.TARGET_COL]].copy()
out['y_score']=te_s2
out['y_pred_0.5']=(te_s2>=0.5).astype(int)
out['y_pred_tuned']=(te_s2>=thr).astype(int)
out['threshold_tuned']=thr
out['model']='static_logreg_history'
eu.save_predictions(eu.RESULTS_DIR/'preds_05_static_logreg_history.csv', out)

# ---- Personalized concat + history ----
print('\\n=== pers_concat_history ===')
le_tr = LabelEncoder(); p_tr = le_tr.fit_transform(train_df['PATNO'].values)
le_f = LabelEncoder(); p_fit = le_f.fit_transform(fit_df['PATNO'].values)

model = ConcatPersonalized(X_tr.shape[1], len(le_tr.classes_)).to(device)
# need X_tr as float with history — rebuild from train_df with same feat_cols
X_tr = pre.fit_transform(train_df[feat_cols]).astype(np.float32)
X_va = pre.transform(val_df[feat_cols]).astype(np.float32)
crit = train_personalized(
    model,
    torch.tensor(X_tr, device=device),
    torch.tensor(y_tr.astype(np.float32).reshape(-1,1), device=device),
    torch.tensor(p_tr, dtype=torch.long, device=device),
)
va_df2, va_s = online_scores(model, val_df, X_va, val_df[pp.TARGET_COL].values.astype(np.float32).reshape(-1,1),
                             val_patnos, 0.05, crit)
thr_p, _ = eu.tune_threshold_for_recall(va_df2[pp.TARGET_COL].values, va_s, min_precision=0.35)

model_f = ConcatPersonalized(X_fit.shape[1], len(le_f.classes_)).to(device)
crit_f = train_personalized(
    model_f,
    torch.tensor(X_fit, device=device),
    torch.tensor(y_fit, device=device),
    torch.tensor(p_fit, dtype=torch.long, device=device),
)
te_df2, te_s = online_scores(model_f, test_df_f, X_te, y_te, test_df_f['PATNO'].unique().tolist(), 0.05, crit_f)
y2 = te_df2[pp.TARGET_COL].values
for mode, t in [('thr_0.50', 0.5), ('thr_recall_tuned', thr_p)]:
    m = eu.metrics_at_threshold(y2, te_s, t)
    eu.save_result_row(metrics_path, dict(
        model='pers_concat', variant='history_features', subgroup='all',
        threshold_mode=mode, **m
    ))
    print(mode, {k: round(m[k],3) for k in ['fall_recall','fall_precision','macro_f1','roc_auc']})

out = te_df2[['PATNO','VISIT_NUM','Falls in past 12 months', pp.TARGET_COL]].copy()
out['y_score']=te_s
out['y_pred_0.5']=(te_s>=0.5).astype(int)
out['y_pred_tuned']=(te_s>=thr_p).astype(int)
out['threshold_tuned']=thr_p
out['model']='pers_concat_history'
eu.save_predictions(eu.RESULTS_DIR/'preds_05_pers_concat_history.csv', out)

print('\\nDone ->', metrics_path)
display(pd.read_csv(metrics_path))
"""
        ),
    ],
)


# ---------------------------------------------------------------------------
# 06 Compare
# ---------------------------------------------------------------------------
nb_write(
    "06_Compare_All.ipynb",
    [
        md(
            """# 06 Compare All — Does Personalization Help Recall?

Loads metrics from notebooks 02–05 and summarizes:

1. Overall (all patients): static vs personalized vs naive  
2. Recall-tuned vs 0.5 threshold  
3. Subgroups: no prior falls vs prior falls  
4. History-aware static vs personalized  

**Primary success criteria for personalization:** higher Fall **recall** at similar precision, and/or gains on the **no_prior_falls** subgroup.
"""
        ),
        code(SETUP),
        code(
            """files = sorted(eu.RESULTS_DIR.glob('metrics_*.csv'))
assert files, 'No metrics yet — run notebooks 01→05 first.'
all_m = pd.concat([pd.read_csv(f).assign(source=f.name) for f in files], ignore_index=True)
print('Loaded', len(all_m), 'rows from', len(files), 'files')
display(all_m.head())
"""
        ),
        md("## 1. Overall leaderboard (subgroup=all, recall-tuned)"),
        code(
            """overall = all_m[(all_m['subgroup'] == 'all') & (all_m['threshold_mode'] == 'thr_recall_tuned')].copy()
# if subgroup missing (some files), treat as all
if overall.empty:
    overall = all_m[all_m['threshold_mode'] == 'thr_recall_tuned'].copy()
    if 'subgroup' in overall.columns:
        overall = overall[overall['subgroup'].fillna('all') == 'all']

cols = [c for c in ['model','variant','fall_recall','fall_precision','fall_f1','macro_f1','roc_auc','pr_auc','accuracy','threshold','source'] if c in overall.columns]
board = overall[cols].sort_values('fall_recall', ascending=False)
display(board)
board.to_csv(eu.RESULTS_DIR / 'comparison_overall_recall_tuned.csv', index=False)
print('Saved comparison_overall_recall_tuned.csv')
"""
        ),
        md("## 2. Threshold 0.5 vs recall-tuned (Fall recall)"),
        code(
            """piv = all_m.copy()
if 'subgroup' in piv.columns:
    piv = piv[piv['subgroup'].fillna('all') == 'all']
piv = piv.pivot_table(
    index=['model','variant'] if 'variant' in piv.columns else ['model'],
    columns='threshold_mode',
    values='fall_recall',
    aggfunc='max'
).reset_index()
display(piv)
"""
        ),
        md("## 3. Subgroup view (from notebook 04)"),
        code(
            """sub = all_m[all_m['source'] == 'metrics_04_subgroups.csv'].copy()
if sub.empty:
    print('No subgroup metrics yet — run notebook 04.')
else:
    sub = sub[sub['threshold_mode'] == 'thr_recall_tuned']
    display(sub.pivot_table(index='model', columns='subgroup', values='fall_recall', aggfunc='max'))
    fig, ax = plt.subplots(figsize=(10, 5))
    for sg, color in [('no_prior_falls','#42a5f5'), ('prior_falls','#ef5350'), ('all','#66bb6a')]:
        s = sub[sub['subgroup']==sg].sort_values('model')
        ax.plot(s['model'], s['fall_recall'], marker='o', label=sg, color=color)
    ax.set_ylabel('Fall recall')
    ax.set_title('Fall recall by subgroup (recall-tuned)')
    ax.tick_params(axis='x', rotation=45)
    ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0,1)
    plt.tight_layout(); plt.show()
"""
        ),
        md("## 4. History-aware: does personalization still help?"),
        code(
            """hist = all_m[all_m['source'] == 'metrics_05_history.csv'].copy()
if hist.empty:
    print('No history metrics yet — run notebook 05.')
else:
    hist = hist[hist['threshold_mode']=='thr_recall_tuned']
    display(hist[['model','variant','fall_recall','fall_precision','macro_f1','roc_auc']])
"""
        ),
        md("## 5. Verdict helper"),
        code(
            """# Compare best static vs best personalized on fall_recall (overall, recall-tuned)
cand = board.copy()
static = cand[cand['model'].astype(str).str.startswith('static') | cand['model'].astype(str).str.startswith('naive')]
pers = cand[cand['model'].astype(str).str.startswith('pers')]
print('Best static/naive by Fall recall:')
display(static.head(3) if len(static) else static)
print('Best personalized by Fall recall:')
display(pers.head(3) if len(pers) else pers)

if len(static) and len(pers):
    br_s = static.iloc[0]['fall_recall']
    br_p = pers.iloc[0]['fall_recall']
    print(f'\\nDelta Fall recall (best pers - best static/naive): {br_p - br_s:+.3f}')
    if br_p > br_s + 0.02:
        print('Verdict: personalization IMPROVES Fall recall on this setup.')
    elif br_p < br_s - 0.02:
        print('Verdict: personalization does NOT improve Fall recall vs best static/naive.')
    else:
        print('Verdict: personalization is roughly TIED with best static/naive on Fall recall.')
"""
        ),
    ],
)


# README
readme = Path(__file__).resolve().parent / "README.md"
readme.write_text(
    """# Pipeline_Personalization_Eval

Focused study: **does personalization improve fall prediction and Fall recall?**

## Run order

From `notebooks/`:

1. `01_Dataset_With_PartII.ipynb` — merge UPDRS Part II  
2. `02_Static_Threshold_Recall.ipynb` — static models + recall thresholds  
3. `03_Personalized_Threshold_Recall.ipynb` — linear / concat personalized + recall thresholds  
4. `04_Subgroup_PastFalls.ipynb` — no-prior-falls vs prior-falls  
5. `05_History_Aware_Models.ipynb` — explicit history vs personalized  
6. `06_Compare_All.ipynb` — leaderboard + verdict  

Results land in `results/` (`metrics_*.csv`, `preds_*.csv`).

## Design notes

- Leakage-safe imputation via `preprocess.py` (train-only fill stats)  
- Same patient split seed (`42`) across notebooks  
- Primary metrics: **Fall recall**, Fall precision, Macro F1, ROC-AUC  
"""
)
print("wrote README.md")
print("done")
