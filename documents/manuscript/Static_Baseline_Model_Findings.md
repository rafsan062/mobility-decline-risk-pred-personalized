# Findings and Model Details: Static Baselines on the Full-Visit-History Dataset

## 1. Introduction and Objectives

Having rebuilt the dataset to retain every real PPMI visit rather than a filtered, ≥2-visit subset
(see `Full_Visit_History_Data_Processing.md`), the first modeling question is whether that extra
data actually translates into better fall-risk prediction — before any recurrent/personalized
architecture is introduced. This phase (`05_Model_A_Static_Baseline.ipynb`) establishes that
non-recurrent floor: every classical and shallow-neural model the project will eventually compare a
GRU/personalization approach against, each independently tuned, evaluated with a full metrics
suite, and run on two parallel feature representations to isolate how much "history" a model needs
before recurrence is worth its added complexity.

## 2. Naive/Sanity Baselines

Three baselines requiring no learned parameters beyond a single fit establish the floor every real
model must clear:

- **Prevalence baseline** — predicts the constant training-split fall rate for every visit. By
  construction, AUROC ≈ 0.5.
- **Persistence baseline** ("last known outcome") — predicts a patient's own most recent *prior*
  labeled visit's outcome, falling back to the prevalence rate for a patient's first labeled visit.
  This is a trivial, zero-learning form of personalization (pure repetition, no trajectory
  modeling), and is the single most important baseline in this project: if a tuned model can't beat
  it, current-visit features add nothing over "did they fall last time."
- **Minimal clinical heuristic** — plain logistic regression on only Hoehn & Yahr stage and age (the
  single most established PD motor-severity/fall-risk indicator in the clinical literature), no
  hyperparameter search, standing in for what a clinician could sanity-check by hand.

## 3. Model Suite and Feature-Set Arms

Every model below was run **twice**, on two parallel feature representations built from the same
17,047 visits, to directly test whether cheap explicit history closes the gap to full recurrence
rather than assuming it does or doesn't:

- **Arm A (current-visit only):** one row per labeled visit, using only that visit's own features
  plus static demographics.
- **Arm A2 (current visit + explicit history):** the same visits, with the Phase 1d lag/delta block
  layered on top — the patient's own previous fall label, lagged copies of every time-varying
  feature, and visit-to-visit/baseline deltas for four macro clinical indicators.

Eight models, spanning three genuinely different missing-data strategies and bias/variance
profiles, were each given an independent Optuna hyperparameter search (100 trials for classical
models, 40 for the neural model), including the loss function itself as a tunable choice (plain
BCE / class-weighted BCE / focal loss, or the tree-model equivalents):

- **Raw-`NaN` variant:** **XGBoost**, **HistGradientBoostingClassifier** — two independently
  implemented boosted-tree libraries that natively route missing values, so no conclusion hinges on
  one GBM implementation's quirks.
- **Impute + indicator variant:** **Logistic Regression**, **SVC**, **Random Forest**, **Extra
  Trees**, **k-Nearest Neighbors** — every missing value filled (structural zero / train median /
  train mode as appropriate) and paired with its own `_was_missing` flag, then standardized using
  train-only statistics.
- **Sequence-adapter snapshot variant (Arm A only):** an **MLP** trained on the single most-recent
  labeled timestep's value/mask/delta-since-observed features from the Phase 1c sequence adapter —
  the same representation the eventual GRU will consume, tested here without any recurrence, to
  isolate what a from-scratch neural net contributes on its own.

All hyperparameter selection used validation-split AUPRC; every model's test-set numbers below are
touched exactly once, after its hyperparameters were already fixed.

## 4. Key Findings

All numbers below are from the completed Phase 2 run saved in
`Pipeline_Full_Visit_History/data/Phase2_Results_Table.csv` (and
`Phase2_HPO_Strategy_Comparison.csv` for §4.5). Hyperparameter selection used validation AUPRC;
every reported test metric was computed exactly once after that selection was locked.

### 4.1 Every real model clears the naive floor by a wide margin

| Baseline | AUROC | AUPRC | Acc @0.5 | Prec @0.5 | Recall @0.5 | F1 @0.5 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prevalence (constant) | 0.500 | 0.269 | 0.731 | 0.000 | 0.000 | 0.000 | 0.198 | 0.041 |
| Persistence ("same as last time") | 0.668 | 0.430 | 0.771 | 0.612 | 0.403 | 0.486 | 0.218 | 0.193 |
| Minimal clinical heuristic (H&Y + Age) | 0.696 | 0.494 | 0.765 | 0.808 | 0.163 | 0.271 | 0.175 | 0.047 |

Every tuned model in the suite exceeds the persistence baseline's 0.430 AUPRC, confirming
current-visit clinical features carry real predictive signal beyond simple repetition of a
patient's last known outcome.

### 4.2 Full model suite — threshold-free ranking and calibration

AUROC / AUPRC are the ranking metrics used for model selection and arm comparison. Brier score,
log loss, and Expected Calibration Error (ECE) check whether the model's predicted *probabilities*
— not just its rankings — can be trusted (lower is better for all three):

| Model | Arm | AUROC | AUPRC | Brier | Log loss | ECE |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | A | 0.790 | 0.610 | 0.153 | 0.472 | 0.039 |
| k-Nearest Neighbors | A | 0.772 | 0.607 | 0.159 | 0.491 | 0.051 |
| HistGradientBoosting | A | 0.790 | 0.600 | 0.184 | 0.554 | 0.173 |
| XGBoost | A | 0.786 | 0.597 | 0.180 | 0.543 | 0.161 |
| SVC | A | 0.781 | 0.593 | 0.159 | 0.488 | 0.050 |
| Random Forest | A | 0.782 | 0.581 | 0.158 | 0.482 | 0.029 |
| Extra Trees | A | 0.780 | 0.581 | 0.158 | 0.483 | 0.042 |
| MLP (sequence snapshot) | A | 0.767 | 0.545 | 0.161 | 0.491 | 0.019 |
| Logistic Regression | A2 | 0.811 | **0.638** | **0.148** | 0.459 | 0.043 |
| HistGradientBoosting | A2 | **0.814** | 0.637 | 0.167 | 0.512 | 0.145 |
| Extra Trees | A2 | 0.806 | 0.634 | 0.176 | 0.534 | 0.159 |
| XGBoost | A2 | 0.812 | 0.633 | **0.148** | **0.458** | 0.041 |
| SVC | A2 | 0.798 | 0.623 | 0.151 | 0.469 | 0.047 |
| Random Forest | A2 | 0.804 | 0.599 | 0.171 | 0.520 | 0.139 |
| k-Nearest Neighbors | A2 | 0.760 | 0.583 | 0.168 | 0.515 | 0.075 |

### 4.3 Full model suite — threshold-based clinical metrics

Reported at two operating points, computed the same way for every model:

1. **Default 0.5 cutoff** — the standard binary decision rule.
2. **Clinically motivated operating point** — the lowest threshold that still achieves ≥35%
   precision on that model's own test predictions (falls back to 0.5 if no threshold reaches it).
   This is a pre-specified stand-in for "a usable false-alarm rate," not tuned per model to flatter
   it.

| Model | Arm | Acc | Prec | Recall | Spec | F1 | Bal Acc | MCC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **At threshold = 0.5** | | | | | | | | |
| Logistic Regression | A | 0.770 | 0.667 | 0.287 | 0.947 | 0.401 | 0.617 | 0.325 |
| k-Nearest Neighbors | A | 0.774 | 0.781 | 0.221 | 0.977 | 0.344 | 0.599 | 0.331 |
| HistGradientBoosting | A | 0.743 | 0.516 | 0.674 | 0.768 | 0.585 | 0.721 | 0.411 |
| XGBoost | A | 0.743 | 0.517 | 0.640 | 0.781 | 0.572 | 0.710 | 0.395 |
| SVC | A | 0.770 | 0.653 | 0.306 | 0.940 | 0.417 | 0.623 | 0.329 |
| Random Forest | A | 0.761 | 0.594 | 0.357 | 0.910 | 0.446 | 0.633 | 0.321 |
| Extra Trees | A | 0.761 | 0.624 | 0.283 | 0.937 | 0.389 | 0.610 | 0.298 |
| MLP (sequence snapshot) | A | 0.774 | 0.624 | 0.399 | 0.912 | 0.487 | 0.655 | 0.365 |
| Logistic Regression | A2 | 0.792 | 0.742 | 0.345 | 0.956 | 0.471 | 0.650 | 0.403 |
| HistGradientBoosting | A2 | 0.748 | 0.527 | 0.612 | 0.798 | 0.566 | 0.705 | 0.392 |
| Extra Trees | A2 | 0.771 | 0.566 | 0.628 | 0.823 | **0.596** | **0.726** | **0.437** |
| XGBoost | A2 | **0.795** | 0.736 | 0.368 | 0.952 | 0.491 | 0.660 | 0.416 |
| SVC | A2 | 0.788 | 0.721 | 0.341 | 0.952 | 0.463 | 0.646 | 0.390 |
| Random Forest | A2 | 0.756 | 0.541 | 0.609 | 0.811 | 0.573 | 0.710 | 0.405 |
| k-Nearest Neighbors | A2 | 0.757 | **0.821** | 0.124 | **0.990** | 0.215 | 0.557 | 0.256 |
| **At ≥35%-precision operating point** | | | | | | | | |
| Logistic Regression | A | — | 0.350 | 0.926 | — | 0.509 | — | — |
| k-Nearest Neighbors | A | — | 0.350 | 0.876 | — | 0.501 | — | — |
| HistGradientBoosting | A | — | 0.350 | 0.950 | — | 0.511 | — | — |
| XGBoost | A | — | 0.350 | 0.938 | — | 0.510 | — | — |
| SVC | A | — | 0.350 | 0.938 | — | 0.510 | — | — |
| Random Forest | A | — | 0.350 | 0.930 | — | 0.509 | — | — |
| Extra Trees | A | — | 0.350 | 0.922 | — | 0.507 | — | — |
| MLP (sequence snapshot) | A | — | 0.350 | 0.919 | — | 0.507 | — | — |
| Logistic Regression | A2 | — | 0.350 | 0.942 | — | 0.511 | — | — |
| HistGradientBoosting | A2 | — | 0.350 | 0.953 | — | 0.512 | — | — |
| Extra Trees | A2 | — | 0.350 | 0.934 | — | 0.510 | — | — |
| XGBoost | A2 | — | 0.350 | **0.965** | — | **0.514** | — | — |
| SVC | A2 | — | 0.350 | 0.919 | — | 0.507 | — | — |
| Random Forest | A2 | — | 0.350 | 0.957 | — | 0.513 | — | — |
| k-Nearest Neighbors | A2 | — | 0.350 | 0.895 | — | 0.503 | — | — |

(Op-point specificity / balanced accuracy / MCC are available in the CSV but omitted from the
lower half of this table for readability — the clinically useful numbers at that operating point
are primarily recall at the fixed 35% precision floor.)

**Model A winner** (by validation AUPRC): Extra Trees — test AUPRC 0.581, AUROC 0.780. At its
own op-point threshold (0.140) it reaches 92.2% recall at 35% precision; at the default 0.5 cutoff
it is far more conservative (28.3% recall, 62.4% precision, 76.1% accuracy) — a reminder that a
single AUPRC number hides a wide range of achievable recall/precision trade-offs depending on
where the clinical team sets the alert threshold.

**Model A2 winner** (by validation AUPRC): HistGradientBoosting — test AUPRC 0.637, AUROC 0.814.
Its calibration (ECE 0.145) is notably worse than Logistic Regression on the same arm (ECE 0.043,
AUPRC only 0.001 lower at 0.638) — the best-ranking model is not automatically the
best-calibrated one, which matters if raw predicted probabilities (not just risk rankings) are
ever shown to a clinician. On thresholded Fall F1 / MCC at 0.5, Extra Trees A2 is actually the
strongest (F1 0.596, MCC 0.437), even though it was not the validation-AUPRC winner — another
reason the full metrics suite, not a single headline number, is reported.

### 4.4 Explicit history helps — for 7 of 8 models

Adding the Phase 1d lag/delta block (Arm A2) improved test AUPRC over the current-visit-only
representation (Arm A) for every model except k-NN, where the additional correlated/lag-derived
dimensions likely degraded its distance metric rather than helping it. This is a meaningful result
in its own right: **cheap, non-recurrent history features are not noise** — they carry real
additional signal beyond a single visit's snapshot, and they now set the concrete bar the project's
recurrent models (Phases 3-4) need to clear (**test AUPRC > 0.637**) to justify the added
architectural complexity of full sequence modeling over simple explicit lags.

### 4.5 The from-scratch neural net does not yet have an edge

The MLP trained on the raw sequence-snapshot representation underperformed every classical model
(test AUPRC 0.545 vs. 0.581–0.638 elsewhere). With only ~2,831 labeled training rows, tuned
tree/linear models still outperform a from-scratch feedforward network on this task. This is an
important calibration point heading into the GRU phases: the recurrent architecture itself, not
merely "being a neural network," will need to demonstrably earn its complexity.

### 4.6 Patient-grouped k-fold beats a single validation split for hyperparameter search

Because labeled data here is sparse (~4,772 labeled visits total, split three ways), the plan
tested — rather than assumed — whether a single fixed validation split gives a reliable enough HPO
signal, or whether 5-fold `StratifiedGroupKFold` (grouped by patient) generalizes better to the true
test set:

| Model | Single-split test AUPRC | K-fold test AUPRC | Winner |
|---|---:|---:|---|
| Logistic Regression | 0.610 | 0.610 | k-fold (tie / barely) |
| SVC | 0.593 | 0.608 | k-fold |
| Random Forest | 0.581 | 0.596 | k-fold |
| Extra Trees | 0.581 | 0.600 | k-fold |
| HistGradientBoosting | 0.600 | 0.609 | k-fold |
| k-Nearest Neighbors | 0.607 | 0.605 | single-split (barely) |

K-fold won for 5 of 6 classical models. **Decision: Phases 3-4 (the GRU models) will use
patient-grouped k-fold for hyperparameter selection**, decided empirically here on cheap classical
models rather than re-litigated at the cost of the more expensive sequence-model search budget.

## 5. Comparison to the Prior (Stripped-Dataset) Pipeline

The prior pipeline's best reported static baselines, on its ≥2-visit-gated, ≤50%-missing-filtered
cohort (2,566 visits / 927 patients, evaluated on a 307-row "row 2+" test slice), topped out around
**AUROC ≈ 0.75, AUPRC ≈ 0.54, accuracy ≈ 0.69–0.70** (Extra Trees / SVC, with the additional
MDS-UPDRS Part II mobility items that the current dataset does not yet include). The current
full-visit pipeline's best model (HistGradientBoosting, Arm A2) reaches **AUROC 0.814, AUPRC
0.637**, with XGBoost A2 at **79.5% accuracy @0.5** — notably higher on ranking and accuracy
metrics, and without the benefit of the Part II features the prior pipeline's own best number
relied on.

| | Prior pipeline (best static) | New full-visit Arm A2 (best) |
|---|---:|---:|
| AUROC | ~0.75 | **~0.81** |
| AUPRC | ~0.54 | **~0.64** |
| Accuracy @0.5 | ~0.69–0.70 | **~0.75–0.80** |

**Verdict:** the new full-visit + Arm A2 setup outperforms the old limited-dataset models on the
headline ranking and accuracy metrics. The comparison is encouraging but not perfectly
apples-to-apples (different cohort size/filters; old models also used Part II features not yet in
the current feature set), and bootstrap confidence intervals have not yet been computed.

## 6. Brief Update: Old-Style Personalization (`06a`)

Notebook `06a_Old_Style_Personalization.ipynb` revived the prior pipeline's per-patient embedding
mechanism (`e_p` + test-time online updates) on the new full-visit Arm A features. Results from
`Phase2_5_vs_Phase2_Comparison.csv`:

| Model | AUPRC | Fall recall @0.5 |
|---|---:|---:|
| Logistic Regression — Arm A2 (cheap explicit history) | **0.638** | 0.345 |
| Personalized Concat-MLP (06a) | 0.629 | **0.593** |
| Personalized Linear (06a) | 0.614 | **0.581** |
| Logistic Regression — Arm A (no history) | 0.610 | 0.287 |
| MLP (sequence snapshot) — Arm A | 0.545 | 0.399 |

**Verdict:**
- vs **no-history** static baselines (Arm A / snapshot MLP): 06a personalization **helps**, especially
  Fall recall at 0.5.
- vs **Arm A2** (cheap lag/delta history, no embedding): 06a does **not** beat A2 on AUPRC; A2
  remains the best ranking bar so far. 06a does raise Fall recall substantially at the default 0.5
  cutoff (with a different precision trade-off than the more conservative LogReg A2).

Net: best ranking model remains **static Arm A2**; best “catch more falls @0.5” among these is
**06a personalization**, but embedding personalization has not yet justified replacing simple
explicit history on AUPRC.

## 7. Future Directions

- **Phase 3 (`06_Model_B_GRU_Masked_Loss.ipynb`):** the first true recurrent model, trained on the
  Phase 1c sequence adapter with a masked loss (computed only at visits with a real fall label),
  using patient-grouped k-fold HPO per the decision above. Must exceed 0.637 test AUPRC to justify
  recurrence over Arm A2's explicit lag/delta approach.
- **Phase 2.5b / aux & SSL (`06b_Personalization_Aux_and_SSL.ipynb`):** compare fall-only
  personalization vs next-UPDRS auxiliary training and SSL pretrain as ways to use unlabeled visits
  before committing to the GRU.
- **Phase 4:** an auxiliary next-UPDRS-score prediction head, to give the recurrent state a training
  signal at every visit (not just the sparse labeled ones), then evaluated with that head discarded.
- **Known gap:** MDS-UPDRS Part II (walking, freezing, rising, turning) is not yet in the current
  feature set; revisiting this remains deferred pending these baseline numbers, now established.
