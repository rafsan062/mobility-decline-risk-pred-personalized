# Mobility Decline Risk Prediction for PD Patients

Private research workspace for **prospective fall-risk prediction** in Parkinson’s disease using longitudinal **PPMI** clinical data, with a focus on whether **patient-level personalization** (embeddings / online adaptation) improves over strong static baselines.

**GitHub:** [rafsan062/mobility-decline-risk-pred-personalized](https://github.com/rafsan062/mobility-decline-risk-pred-personalized) (private)

---

## Research objective

Predict whether a PD patient will report falls in a **future ~12-month window**, using only information available **at or before the current visit**.

Secondary questions:

1. Does keeping **full visit history** (instead of falls-questionnaire–only visits) improve ranking metrics?
2. Do **delta / history features** help beyond a current-visit snapshot?
3. Do **personalized** models (patient embeddings + online adaptation) beat static ML on held-out patients—especially **fall recall**?

This repo is **not** the separate public landmark/SHAP package ([`Parkinsons-Fall-Risk-Prediction`](https://github.com/rafsan062/Parkinsons-Fall-Risk-Prediction)). That project is a cross-sectional 26-feature analysis with a SHAP→LLM handoff. This private repo tracks the **longitudinal + personalization** line of work.

---

## Data (not in git)

Raw and derived patient-level PPMI tables are **excluded** via `.gitignore`. Reproduce locally with authorized PPMI downloads and the pipeline notebooks.

Typical local layout (ignored):

| Path | Contents |
|------|----------|
| `Data/` | Dated PPMI downloads (e.g. `01Jul2026`) |
| `Reference_Data/` | Earlier dated extracts + codebook |
| `Pipeline/data/` | Built longitudinal tables (`Longitudinal_Final_Data_V3*.csv`, etc.) |
| `Pipeline_Full_Visit_History/raw_data/` + `data/` | Full-visit rebuild inputs/outputs |
| `Pipeline_Personalization_Eval/data/` | Part II–augmented modeling table |

---

## Repository structure

```
├── Pipeline/                         # Longitudinal V3/V4 + personalization prototypes
│   ├── notebooks/01…10 + preprocess.py
│   └── data/                         # (gitignored patient CSVs; Feature_Dictionary tracked)
├── Pipeline_Full_Visit_History/      # Rebuild keeping every recorded visit (~17k visits)
│   ├── notebooks/01…06*
│   └── data/                         # aggregate Phase2 result CSVs tracked; full tables ignored
├── Pipeline_Personalization_Eval/    # Focused static vs personalized recall study
│   ├── notebooks/01…06, preprocess.py, eval_utils.py
│   └── results/                      # aggregate metrics tracked; preds_* ignored
├── documents/                        # Progress reports, experiment plan, manuscript notes
├── Archive/                          # Legacy notebooks, early V2/V3 results, feature docs
└── README.md
```

### Active pipelines (run order)

| Pipeline | Purpose | Key notebooks |
|----------|---------|----------------|
| **`Pipeline/`** | Prospective longitudinal build → leakage-safe preprocess → static + personalized models | `01` extract → `02` NaN → `03` FE → `04` EDA → `05` baselines → `06`–`10` personalization variants |
| **`Pipeline_Full_Visit_History/`** | Keep every instrument visit; missingness EDA; Phase 2 static baselines ± simple history | `01` build → `02` missingness → `05` static suite → `06a`/`06b` personalization experiments |
| **`Pipeline_Personalization_Eval/`** | Fair recall-tuned comparison of static vs personalized (+ history) | `01`…`06_Compare_All` |

Legacy / historical code lives under `Archive/` (including early `Model_Development.ipynb`, V2/V3 notebooks, and `Personalized_Prototype/`).

---

## Methodology (grounded in current code)

1. **Cohort:** PPMI PD participants (`COHORT == 1`), including enrolled / complete / withdrawn-deceased where histories are valid (see `documents/report/Progress_Update.md`).
2. **Target:** Prospective falls (`FLNFR12M` / next-visit alignment). Binary “any fall in next ~12 months” is used in personalization and full-visit baselines; earlier Archive experiments also explored **3-class severity**.
3. **Leakage controls:** Train-only imputation stats (`preprocess.py`); exclusion of `Months_to_next_visit` as a feature; patient-level holdout splits; no use of same-time fall consequence fields as predictors.
4. **Personalization definition:** Global weights + patient embedding \(e_p\), with **online SGD adaptation** of \(e_p\) on unseen test patients after warm-start / zero / proto init (`Pipeline/notebooks/06`–`10`, `Pipeline_Personalization_Eval`).

---

## Experiments and results (from saved reports / CSVs)

Numbers below are taken from repo reports and aggregate result files—not re-estimated in this README pass.

### A. Early longitudinal severity / binary (Archive V3)

From `Archive/future_severity_model_results_v3_cv.csv` and `project_improvement_report.md`:

| Setting | Metric | Value |
|---------|--------|------:|
| Future severity RF (CV) | ROC-AUC (OvR macro) | **0.781** |
| Carry-forward severity heuristic (CV) | ROC-AUC | 0.661 |
| Engineered deltas vs strict baseline | Macro F1 / ROC-AUC | **0.556 / 0.784** vs 0.517 / 0.714 |

### B. `Pipeline/` personalization vs global baselines

From `documents/report/model_summary_and_results.md` (held-out test patients, row 2+):

| Model | Binary F1 | Macro F1 | ROC-AUC |
|-------|----------:|---------:|--------:|
| **SVC (global)** | **0.556** | **0.657** | **0.754** |
| Logistic Regression | 0.546 | 0.650 | 0.753 |
| Explicit non-linear personalized | 0.495 | 0.627 | 0.687 |
| Linear personalized | 0.493 | 0.621 | 0.720 |

**Takeaway recorded in that report:** global models currently beat personalized ones on fully unseen patients; personalization is limited by **cold start** / short histories.

### C. Full-visit-history Phase 2 static baselines

From `documents/report/Phase2_Model_Performance_Summary.md` (~**17,047** visits):

| Arm | Best model (reported) | AUPRC / AUROC |
|-----|------------------------|--------------:|
| Current visit only | Extra Trees | 0.581 / 0.780 |
| Current visit + simple history | HistGradientBoosting | **0.637 / 0.814** |

Progress note (`Progress_Update_Full_Visit_History_Pipeline.md`): best AUROC/AUPRC on the full-history rebuild ~**0.81 / 0.63**, above the older stripped pipeline (~0.75 / 0.54).

### D. Personalization eval (recall-tuned)

From `Pipeline_Personalization_Eval/results/comparison_overall_recall_tuned.csv`: models can be thresholded to very high fall recall (~0.97) at the cost of precision (~0.33–0.37). Static Extra Trees / SVC remain competitive with personalized concat/linear variants on ROC-AUC in that table.

---

## Current progress

| Area | Status |
|------|--------|
| Longitudinal extract + feature dictionary | Done (`Pipeline/`) |
| Leakage-safe preprocessing shared module | Done (`preprocess.py`) |
| Full-visit rebuild + Phase 2 static suite | Done; history features help |
| Personalized linear / nonlinear / warm-start bake-offs | Implemented; **not yet beating** best static models on holdout |
| Focused personalization-vs-static eval | Done (`Pipeline_Personalization_Eval/`) |
| Two-stage severity / production packaging | Open / not the focus of this private tree |

---

## Limitations

- **Internal validation:** exploratory development and evaluation share the same PPMI cohort lineage.
- **Label sparsity / irregular visits:** not every visit has a falls answer; gaps are informative but hard.
- **Cold start:** personalized embeddings need enough visits on new patients to adapt.
- **Class imbalance:** high recall thresholds inflate false positives (see personalization-eval precision).
- **PPMI licensing:** raw/derived patient tables must stay out of version control; results in this README are aggregate only.
- **Remote lag:** GitHub last updated **2026-05-24** with a flat notebook dump; local workspace has substantially more pipeline work (Jul–Aug 2026 progress reports) that has **not** been pushed.

---

## Individual contributions (this research line)

Work represented in this workspace (code, pipelines, and written progress reports):

- Longitudinal PPMI feature extraction and prospective target alignment
- Missingness / sentinel handling and leakage-safe imputation design
- Static baselines (logistic regression, trees, boosting, SVC, MLP) with patient-level splits
- Full-visit-history dataset rebuild and Phase 2 benchmarking
- Personalized embedding models (linear, explicit nonlinear, warm-start / init bake-offs) and the personalization-vs-static evaluation suite
- Documentation: experiment plan, progress updates, feature dictionary, and methodology notes under `documents/`

Legacy cross-sectional modeling (`Archive/Model_Development.ipynb`) is retained for comparison with earlier project baselines.

---

## Environment

- Python 3 (conda/pip)
- Common stack: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
- Personalized / advanced runs also use `torch`, `optuna`, and optionally `xgboost` / `shap` where notebooks import them

Install packages per notebook; no single locked `requirements.txt` at repo root yet (see `Archive/New_Pipeline/requirements.txt` for an older snapshot).

---

## Sync status vs GitHub (audit)

| Item | Remote (May 2026) | Local workspace |
|------|-------------------|-----------------|
| Layout | Flat root notebooks only | Multi-pipeline folders + `documents/` + `Archive/` |
| Notebooks | `01`–`06` (+ simple personalized) | Active `Pipeline` 01–10, full-visit, personalization eval |
| README | Placeholder title only | This document |
| `.gitignore` | None | Added (blocks PPMI + secrets) |
| Data tables (CSV/XLSX/NPZ/etc.) | Not on remote | Present locally; **gitignored** |

**Do not push** any PPMI or derived data tables. This repo tracks **code + documentation** only; metrics quoted above live in Markdown reports under `documents/` / `Archive/`.
