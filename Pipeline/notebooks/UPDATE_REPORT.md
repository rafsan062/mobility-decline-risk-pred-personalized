# Pipeline Update Report

**Date:** 2026-07-16  
**Scope:** Notebooks `02`, `03`, `05`, `06`, `07` (+ new `preprocess.py`). Notebook `08` left unchanged.

---

## Why we changed things

Two issues were making the baseline-vs-personalized comparison less trustworthy:

1. **Imputation leakage** — medians/modes were fit on the *entire* cohort (including test patients) before any split.
2. **`Months_to_next_visit` used as a feature** — that gap is only known after the next visit, so it is not available at prediction time.

Also cleaned up: personalized models (`06`, `07`) now **retrain on train+val after HPO**, so they see the same ~80% non-test patients as the baselines.

Online embedding adaptation on test patients is **kept on purpose** — that is part of the personalized method vs traditional static models.

---

## What changed

| Item | Before | After |
|------|--------|-------|
| Modeling data source | Globally imputed `V4_engineered.csv` | Raw `V3.csv` → split → impute |
| Imputation stats | Fit on all patients | Fit on **train patients only** |
| `Months_to_next_visit` | Used in `05`–`07` | **Excluded** from features |
| Final personalized fit | Train (~60%) only | **Train+val (~80%)** after Optuna |
| Shared code | Duplicated in each notebook | New `preprocess.py` |

---

## New file: `preprocess.py`

Shared leakage-safe helpers used by modeling notebooks:

- Patient-level train / (val) / test split
- Three-tier imputation with **frozen train fill values**
- Sentinel cleaning + deltas (same logic as notebook `03`)
- Feature list that always drops `Months_to_next_visit`
- `prepare_final_train_val(...)` to refit impute on train+val before the final personalized model

---

## Notebook roles (updated)

| Notebook | Role |
|----------|------|
| `01` | Unchanged — build raw prospective `V3.csv` |
| `02` | NaN **analysis** + EDA-only imputed export (not for modeling) |
| `03` / `04` | Feature engineering / EDA on the EDA CSV (not for modeling) |
| `05` | Traditional baselines — uses `preprocess.py` |
| `06` / `07` | Personalized models — uses `preprocess.py` + train+val refit |
| `08` | Ignored for now |
| `09` | Nonlinear personalization bake-off: **Concat-MLP (A)** vs **FiLM (B)** + warm start |
| `10` | Embedding **init/adaptation** bake-off (`zero` / `warm` / `proto` / `warm_shrink` + naive) |

---

## How to re-run

From the `notebooks/` folder, re-run in order:

1. `05_Baseline_Models.ipynb`
2. `06_Personalized_Linear_Model.ipynb`
3. `07_Personalized_Explicit_NonLinear.ipynb`

No need to re-run `01`–`04` unless you want to refresh EDA plots. Modeling no longer depends on `V3_imputed.csv` or `V4_engineered.csv`.

---

## What stayed the same (on purpose)

- Prospective target (next-visit falls, 9–15 month window)
- Patient-grouped splits (`random_state=42`)
- Row-2+ evaluation for all models
- Online embedding updates for personalized models (method, not a bug)
- Structural zero fills for therapy / Part IV + `_isna` flags
