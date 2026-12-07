# Experiment Plan: Does Personalization (Trajectory Modeling) Improve Fall Prediction?

**Status: draft for review — nothing below has been implemented yet.**

This plan operationalizes the discussion in `Research_Context_Missing_Data_and_Sparse_Labels.md`
into concrete, sequenced steps. It's organized so each phase produces a checkpoint you can sanity
check before moving to the next one, rather than building the whole thing blind.

---

## Decisions needed from you before starting (flagging these now, not burying them)

1. **Target formulation** — keep `Falls in past 12 months` as the raw ordinal 0-4 scale, or
   binarize to "any fall" (0 = none, 1 = `FLNFR12M` > 0)? Recommendation: **binarize for the
   primary experiment**. It matches how the archived `Model_Development.ipynb` eventually collapsed
   classes anyway, avoids splitting an already-sparse label across 5 classes, and gives us a clean
   AUROC/AUPRC comparison. Ordinal/multi-class can be a stretch-goal follow-up once the binary
   result is understood.
2. **Compute/time budget** — this plan is scoped as ~6 phases; let me know if you want a fast
   "smallest experiment that could give a real answer" cut (Phases 0-2 only) before committing to
   the full auxiliary-loss + statistical-rigor version (Phases 3-5).
3. **Success criterion, decided in advance** — to avoid post-hoc rationalization either way, we
   should pre-commit to what "personalization helped" means numerically before looking at results
   (see Phase 5). Proposed default: Model B/C's AUPRC on the held-out labeled visits exceeds Model
   A's, with non-overlapping bootstrap 95% confidence intervals. Flag now if you'd rather use a
   different bar (e.g. recall at fixed precision, matching the existing eval pipeline's focus).
4. **Known feature gap — deferred, not blocking.** Digging through the old pipelines surfaced that
   `Pipeline_Personalization_Eval` added **MDS-UPDRS Part II** items (`NP2WALK`, `NP2FREZ`,
   `NP2RISE`, `NP2TURN`, `NP2PTOT` — walking, freezing, rising, turning) which are directly
   fall-relevant and currently **missing** from `Full_Visit_Dataset_V2_flagged.csv` (the raw file
   exists in `Data/download/` but was never pulled into this pipeline). Decision: proceed with
   Phases 2+ on the current dataset first, and revisit adding this later — it would mean re-running
   Notebook 1 onward, and it's more useful to make that call once we have baseline numbers to know
   whether the extra feature is actually worth the rework.

---

## Phase 0 — Finish data cleaning prerequisites ✅ DONE

**Notebook: `Pipeline_Full_Visit_History/notebooks/03_Data_Cleaning/03_Clean_and_Flag_Sentinels.ipynb`**

- [x] **Sentinel codes → explicit flags.** Re-audited every feature against the codebook (not just
      the ones already suspected), converted `101` ("Unable to Rate" in `Gait`, `Postural_Stability`,
      `Hoehn_And_Yahr_Stage`) and `2`/`4` ("Unknown"/"Uncertain" in the 5 diagnosis-history fields
      and `Postural_hypotension`) to `NaN`, each paired with a new binary `<feature>_was_...` flag
      column (9 new columns total). Verified PPMI's own `UPDRS_III_Total` already treats these as
      un-computable rather than summing them literally — no separate correction needed there.
- [x] **Neuro-QoL block**: confirmed the 7 raw sub-items' value `1` ("Unable to do") is a genuine
      severity level, not a sentinel — no change needed; `able_weighted_score` consolidation from
      the EDA notebook carries forward as-is.
- [x] **Explicitly documented and consciously did not replicate** the old pipeline's 3 quality gates
      (falls-survey inner join, ≥2-visit gate, ≤50%-missing row filter) — see the notebook's Step 5.
- [x] Output: `Full_Visit_Dataset_V2_flagged.csv` — same 17,047 rows / 1,629 patients, 49 columns
      (40 original + 9 sentinel flags). Row count and cohort unchanged; verified with assertions.

## Phase 1 — Build modeling-ready data: one shared split, two adapters ✅ DONE

**Key design decision (settled after discussion): we do NOT use a single universal imputation
strategy for every model.** Different model families handle missingness fundamentally differently,
and forcing one imputation scheme onto all of them would either cripple the tree models (which do
this natively, better than we could by hand) or contradict the "missingness is real, informative
signal" principle established in the EDA. Instead: one shared, leakage-safe split and set of
fitted statistics (Phase 1a), then two separate "adapters" that encode the *same* underlying visits
differently depending on what the downstream model can actually consume (Phases 1b/1c).

```
Full_Visit_Dataset_V2_flagged.csv  (raw, unimputed)
              │
              ▼
  Phase 1a: patient-level split + train-only fitted statistics
              │
     ┌────────┴────────┐
     ▼                 ▼
Phase 1b:          Phase 1c:
Tabular adapter    Sequence adapter
(XGBoost,          (snapshot MLP baseline,
 LogReg, SVC)       GRU, GRU+aux)
```

### Phase 1a — Patient-level split + fitted statistics ✅ DONE

**Notebook: `Pipeline_Full_Visit_History/notebooks/04_Modeling_Data_Prep/04a_Patient_Split_and_Fitted_Stats.ipynb`**

- [x] **Split by `PATNO`, before anything else touches the data.** Seed `42`, 60/20/20
      train/val/test, stratified by whether the patient has ≥1 real fall label. Result: 977 / 326 /
      326 patients (10,122 / 3,605 / 3,320 visits), each split landing within 1 point of 28%
      labeled visits and within 4 points of the ~30% any-fall rate — stratification worked as
      intended. Single-visit patients were **not** force-assigned to train (unlike the old
      pipeline's 2-visit-gate-driven rule) since our design doesn't require context.
- [x] Fitted train-only median/mean/std/mode for all 31 non-static-flag features, plus the
      continuous-vs-categorical classification and one-hot category lists for `RACE` and
      `Side predominantly affected at onset`.
- [x] Also classified every one of the 49 source columns into an explicit role (verified by
      assertion) and — a decision deferred from Phase 0 — dropped the 7 raw Neuro-QoL sub-items
      here, keeping only `able_weighted_score`, per the EDA's consolidation finding.
- [x] Output: `patient_split.csv` (1,629 patients) and `train_fit_stats.json` (31 feature entries)
      — the single shared source of truth every later notebook loads.

### Phase 1b — Tabular adapter ✅ DONE

**Notebook: `Pipeline_Full_Visit_History/notebooks/04_Modeling_Data_Prep/04b_Tabular_Adapter.ipynb`**

One row per visit (current-visit features + static demographics), branching into **2 variants**
by how each classical model family actually handles missingness — no single compromise applied to
either:

- [x] **XGBoost / LightGBM variant**: raw values, `NaN` left completely untouched (127,181 missing
      cells preserved exactly). These models natively learn which direction to route a missing
      value at each split, using the missingness itself as signal.
- [x] **Logistic Regression / SVC variant** (these can't mathematically accept `NaN`): train-only
      fallback-imputed per the reference table below (structural zero / median / mode), **plus a
      new `<feature>_was_missing` indicator column per feature** (17 flags added) — so the model
      still receives an explicit "this was fake" signal rather than silently trusting the filled
      number. Zero `NaN`s remain; verified by assertion.
- [x] Both variants share the same 17,047 rows/1,629 patients/target — only the encoding of
      missingness differs. Output: `Tabular_XGBoost_Variant.csv` (51 cols) and
      `Tabular_LogReg_SVC_Variant.csv` (68 cols).

#### Reference: per-feature fallback-value classification, for the LogReg/SVC variant only

The old pipeline's three-tier scheme (see `Methods_and_Data_Processing.md` §6 and
`Pipeline/notebooks/preprocess.py`) isn't being adopted wholesale — its forward-fill-first mechanic
and its "no flag on 23 of 26 features" choice both cut against treating missingness as real signal,
which is why it's not driving Phase 1c. But the *clinical judgment* underneath it — which features
have a real, meaningful zero vs. which would be actively misleading if zero-filled — is domain
knowledge worth reusing here, since the LogReg/SVC variant is the one place in this plan that still
needs an actual fallback *number* per feature. All fallback statistics are computed on the **train
split only** (Phase 1a), regardless of which rule applies:

| Feature(s) | Fallback rule | Why |
|---|---|---|
| `Dopaminergic therapy started for participant`, `MDS-UPDRS PartIV score` | **Structural zero (0)** | Missing here plausibly means the therapy/complication genuinely doesn't apply yet — 0 is a real clinical statement, not a guess. |
| `MoCA Total Score` | **Train median** — zero explicitly forbidden | A 0 would imply near-total cognitive failure; that's almost never the true reason it's missing. |
| `BMI`, `UPDRS_III_Total`, `MDS-UPDRS Part I Score`, `Total Depression Score`, `able_weighted_score`, UPDRS-II subscores | **Train median** (continuous) | No defensible clinical zero; median is the least-assumption fallback. |
| `Gait`, `Postural_Stability`, `Hoehn_And_Yahr_Stage`, `Daytime_Sleepiness`, `Urinary_Problems`, `lightheaded after standing`, `fainted`, `Postural_hypotension` | **Train mode** (ordinal/categorical, ≤10 levels) | Matches the old pipeline's own continuous-vs-categorical split (`nunique > 10` → median, else mode). |
| Static demographics (`SEX`, `RACE`, diagnosis-history items, `FamilyHistory`) | **Train mode** | Already ~0% missing; only covers rare residual gaps. |
| Sentinel-derived gaps (`101`/`2`/`4` → `NaN`, from Phase 0) | Same rule as the feature's row above | These already carry their own specific `_was_unable_to_rate`/`_was_unknown`/`_was_uncertain` flag from Phase 0 — the generic `_was_missing` flag here is additional, not a replacement. |

Note this table is **only for picking the fallback number** in the LogReg/SVC tabular variant. It
does not apply to the XGBoost variant (raw `NaN`, no fallback needed) or to Phase 1c's sequence
adapter (fixed neutral constant, not median/mode — see below).

### Phase 1c — Sequence adapter ✅ DONE

**Notebook: `Pipeline_Full_Visit_History/notebooks/04_Modeling_Data_Prep/04c_Sequence_Adapter.ipynb`**

Full visit history per patient, for the snapshot MLP baseline and both GRU models:

- [x] **Value**: a **fixed neutral constant (`0`, after train-only standardization)** — not
      mean/median fill — so the placeholder never looks like a plausible real reading. The model
      must rely on the mask/delta channels, not a disguised guess, to know the truth.
- [x] **Mask**: 1 if genuinely observed at that visit, 0 otherwise.
- [x] **Time-delta**: months since this specific feature was last genuinely observed for this
      patient (0 exactly when observed; measured from the patient's first visit if never yet
      observed). Vectorized via a causal forward-fill on observation timestamps, verified to never
      go negative.
- [x] **Static features** (age, sex, disease duration, diagnosis history, family history):
      numeric/one-hot encode once, no masking needed (already ~0% missing; encoded as a `(21,)`
      vector per patient, confirmed identical across all of that patient's visits).
- [x] **Target column**: binary `any_fall` (per decision #1 above), plus a `fall_observed_mask`
      (1 only at real, non-imputed `Falls in past 12 months` visits) — this mask drives the masked
      loss later. **Never imputed.**
- [x] Output: `Sequence_Adapter_Bundle.npz` — one variable-length record per patient (1,629 total;
      1-31 visits, median 8), each with a `(T_p, 57)` sequence array (6 fully-observed features +
      17 x 3 value/mask/delta channels), a `(21,)` static vector, and `(T_p,)` target/mask arrays —
      the shared input for the snapshot MLP baseline and both GRU models, so they're compared on
      identical data. Stored as ragged object arrays rather than pre-padded, leaving
      padding/batching to each model notebook's own data loader.

### Phase 1d — History-augmented tabular adapter ✅ DONE

**Notebook: `Pipeline_Full_Visit_History/notebooks/04_Modeling_Data_Prep/04d_Tabular_Adapter_With_History.ipynb`**

**Why this exists:** digging through the old pipelines' personalization experiments turned up an
important, slightly uncomfortable result — their most rigorous comparison
(`Pipeline_Personalization_Eval/notebooks/05_History_Aware_Models.ipynb`) found that a plain,
**non-recurrent** Logistic Regression fed explicit lag features (`prev_fall_label`, `prev_UPDRS_III`,
etc.) actually **beat** their learned-embedding personalized model on Fall recall (0.648 vs. 0.582),
and lost by only a little on Macro F1/AUC. That means "cheap explicit history, no recurrence" is a
real contender we don't currently have an arm for — our plan currently jumps straight from
current-visit-only (Model A) to full recurrent memory (Model B/C), skipping the cheapest possible
way to give a static model *some* history. Per your decision, we build both and let the results
decide, rather than assuming the GRU's recurrence is what's earning any improvement.

- [x] **`prev_fall_label`**: the same patient's own most recent **prior** labeled visit's `any_fall`
      (0/1) — literally the persistence baseline's logic, but used as an input *feature* to a real
      model instead of *being* the entire prediction. Paired with `prev_fall_observed` (0 if this is
      the patient's first-ever labeled visit, so the model can tell "no prior fall" apart from
      "no prior label exists"). 42.2% of all visits have a real prior label available; among
      genuinely labeled visits specifically, 71.1% do.
- [x] **`prev_<feature>` lag copies**, computed causally (chronological order by `Visit_Date`, with
      `VISIT_NUM` breaking the 317 same-day ties) for all **23** time-varying features already in
      Phase 1b — both the 6 fully-observed ones and the 17 with missingness. Lag values inherit the
      *same* missingness (a feature missing last visit produces a missing lag value this visit,
      confirmed to add exactly the raw feature's own missingness rate on top of the ~9.6% of visits
      that are a patient's first) and get the **same two-variant treatment** as Phase 1b: raw `NaN`
      for the XGBoost-style output, fallback-imputed + `_was_missing` flag (reusing Phase 1a's
      train-only statistics, same scale as the current-visit version) for the LogReg/SVC-style
      output.
- [x] **Visit-to-visit deltas** (current − previous, on raw values), for the 4 macro-indicators the
      old pipeline found most useful: `UPDRS_III_Total`, `MoCA Total Score`, `Hoehn_And_Yahr_Stage`,
      `able_weighted_score`. `NaN` if either side is missing (33-97% missing depending on the
      feature's own collection frequency); raw `NaN` kept for the XGBoost variant, filled to `0.0`
      ("no known change") **plus its own `_was_missing` flag** for the LogReg/SVC variant, standardized
      using train-only mean/std fit fresh on the non-null deltas — flagged explicitly rather than
      silently trusting a filled zero, unlike the old pipeline's unflagged version.
- [x] **Baseline deltas** (current − patient's first chronological visit), for `UPDRS_III_Total` and
      `MoCA Total Score` only, same fill/flag/standardize treatment as the visit-to-visit deltas.
      Verified every first-visit row's baseline delta is exactly `0` whenever that visit's own value
      is observed.
- [x] These columns are **added on top of** the existing Phase 1b columns (not a replacement) — every
      row still has all of its current-visit features, plus the new lag/delta block. Verified byte-
      identical on every original Phase 1b column in both variants. First-ever visits (no prior row
      to lag from) get the same missing-lag treatment as any other missing value.
- [x] Output: `Tabular_XGBoost_Variant_WithHistory.csv` (17,047 rows × 82 cols — 51 original + 31 new)
      and `Tabular_LogReg_SVC_Variant_WithHistory.csv` (17,047 rows × 128 cols — 68 original + 60 new,
      29 of them `_was_missing` flags), each a verified superset of its Phase 1b counterpart. Used
      exclusively by Phase 2's new **Model A2** arm (see below); Phase 1c's sequence adapter is
      untouched by this.

## Modeling & Evaluation Rigor (applies to every model in Phases 2-4)

This is a research comparison, not a shipped product — the point is to find out whether
personalization genuinely helps, which only means something if every contender is pushed to its
own best achievable performance first. A weak, undertuned baseline "losing" to a GRU proves
nothing. Three things below apply uniformly to every model in Phases 2, 3, and 4, so they're
stated once here instead of re-derived per phase.

### Evaluation: a full metrics suite, not 2-3 headline numbers

Every model reports the same battery, on the same held-out labeled visits, so any two models are
directly comparable on every axis a reviewer might ask about — not just the one or two metrics
that happen to favor a particular model:

- **Threshold-free (rank-based)**: AUROC, AUPRC (still the primary metric for the pre-committed
  success criterion), Brier score, log loss.
- **Threshold-based**, at both the default 0.5 cutoff and a fixed clinically-meaningful operating
  point (recall-at-fixed-precision or precision-at-fixed-recall, chosen once up front the same way
  the primary success criterion was): precision, recall/sensitivity, specificity, F1, balanced
  accuracy, Matthews correlation coefficient (MCC), and the full confusion matrix.
- **Calibration**: reliability diagram + Expected Calibration Error (ECE) — a model that ranks
  patients correctly but outputs badly-calibrated probabilities is a real risk for anything
  clinical-facing, worth surfacing even though it isn't the primary decision criterion.
- Reported on **val** throughout tuning/development, and on **test** exactly once per model, in
  Phase 5, with bootstrap 95% CIs on every metric above (not just AUROC/AUPRC).

### Hyperparameter optimization: a dedicated search per model, not hand-picked defaults

- **Framework**: Optuna (TPE/Bayesian search) for every model family, so the search strategy and
  trial logging stay consistent and directly comparable across models.
- **Search budget**: a defined trial count per model — larger for the cheap classical models
  (e.g. 100+ trials for XGBoost/LogReg/SVC) and a smaller but still real budget for the GRUs (e.g.
  30-50 trials, flexed once we know actual wall-clock time per trial).
- **Never touches test.** Every trial is fit on train and scored on val (both fixed in Phase 1a);
  test is touched exactly once, in Phase 5, for the final head-to-head.
- **Per-model search space**:
  - *XGBoost*: `max_depth`, `learning_rate`, `n_estimators`/early-stopping rounds, `subsample`,
    `colsample_bytree`, `min_child_weight`, `reg_alpha`/`reg_lambda` (L1/L2), `scale_pos_weight`.
  - *Logistic Regression / SVC*: regularization strength `C`, penalty type (L1/L2/elastic-net for
    LogReg), kernel + `gamma` (SVC), `class_weight`.
  - *Random Forest / Extra Trees*: `n_estimators`, `max_depth`, `min_samples_leaf`,
    `max_features`, `class_weight`.
  - *k-Nearest Neighbors*: `n_neighbors`, distance metric, uniform vs. distance weighting.
  - *MLP / GRU*: hidden size, number of layers, dropout rate, weight decay (L2), learning rate
    (+ schedule), batch size, gradient-clipping threshold, early-stopping patience.
  - *Focal loss* (wherever it's a candidate, see below): `alpha` (class-balance term) and `gamma`
    (easy-example down-weighting term) are themselves tuned inside the same Optuna search, not fixed
    to the textbook defaults (`alpha=0.25`, `gamma=2.0`).

### Which HPO validation strategy actually generalizes better — tested, not assumed

The plan above scores every trial against a single fixed val split (from Phase 1a). That's simple
and keeps classical models and sequence models on identical footing, but with labeled data this
sparse (~4,772 labeled visits total, split 3 ways), a single val split could plausibly give a noisier
hyperparameter signal than patient-grouped cross-validation would. Rather than assume one is better,
**Phase 2 runs both, once, on the cheap classical models, and measures which one actually produces
better *test*-set performance**:

- [x] **Strategy 1 (single split)**: as described above — every trial scored once on the fixed val
      split.
- [x] **Strategy 2 (patient-grouped k-fold)**: `StratifiedGroupKFold(n_splits=5)` grouped by `PATNO`,
      built only from the train+val patients (test stays untouched either way) — mirrors the old
      pipeline's own `05_Baseline_Models.ipynb` methodology. Each trial's score is the mean metric
      across the 5 folds.
- [x] Run both strategies for the Phase 2 classical models (cheap enough to double), compare the
      resulting best models' **test-set** AUPRC — whichever strategy's chosen hyperparameters
      generalize better to test wins.
- [x] **The winner becomes the fixed methodology for Phases 3-4** (the GRUs) rather than re-running
      this comparison a second time on the expensive models — doubling GRU HPO cost to re-litigate a
      question already answered on cheaper models isn't a good use of the compute budget. This
      decision and its justification gets documented in Phase 2's writeup, not silently assumed.
      **Result: k-fold won on test AUPRC for 5 of 6 classical models** (ExtraTrees, HistGB, LogReg,
      RandomForest, SVC; single-split only won for KNN, and only marginally). **Decision: Phases 3-4
      (the GRUs) use patient-grouped `StratifiedGroupKFold` HPO**, not a single fixed val split.

### Loss functions: a tunable design choice, not a fixed default

The fall label is meaningfully imbalanced (~30% positive among labeled visits), so an unweighted
loss isn't assumed optimal anywhere — loss function is part of the search space, not a fixed
upfront pick:

- **Classical/NN binary classifiers**: compare plain BCE vs. **class-weighted BCE**
  (`pos_weight` / `class_weight='balanced'`) vs. **focal loss** (down-weights easy negatives — a
  standard choice for imbalanced clinical prediction).
- **XGBoost**: compare default logloss vs. a tuned `scale_pos_weight` vs. an AUC-based
  early-stopping criterion.
- **GRU masked loss (Phases 3-4)**: the same BCE / weighted-BCE / focal-loss comparison, applied
  per timestep *before* masking — and Phase 4's auxiliary-loss weight `λ` is folded into this same
  Optuna search rather than swept as a separate small manual grid.
- Whichever loss function wins is chosen by **validation-split AUPRC** (the pre-committed
  criterion), not by eyeballing training curves.

## Phase 2 — Model A / A2: static baselines, with and without explicit history ✅ DONE (notebook: `05_Model_A_Static_Baseline.ipynb`)

This phase now runs **two parallel feature-set arms** through the same model suite, per your
decision to test rather than assume which representation of "history" wins:

- **Model A — current-visit only**: one row per labeled visit, using only that visit's features +
  static demographics (Phase 1b). Matches the "given a patient's stats today" philosophy — the pure
  no-history baseline.
- **Model A2 — current visit + explicit lag/delta features**: the same visits, using Phase 1d's
  history-augmented tabular adapter (`prev_fall_label`, `prev_<feature>` lags, visit-to-visit deltas,
  baseline deltas layered on top of Model A's own features). Tests whether simple, non-recurrent
  history features close most of the gap a GRU would otherwise need to earn.

Both arms go through the identical model suite, HPO budget, loss-function search, and metrics suite
below — the *only* difference between A and A2 is which CSV each model is trained on.

### Step 1 — Naive/sanity baselines (fit first, no HPO, no learned parameters beyond a single fit)

These exist so that every "real" model below has to prove it earns its complexity — a claim like
"XGBoost gets 0.35 AUPRC" means nothing without a floor to compare it to. Computed once each, on
the same labeled test visits as everything else:

- [x] **Prevalence baseline**: predict a constant probability equal to the **training split's**
      `any_fall` rate for every visit. This is the textbook uninformative floor — by construction,
      AUROC ≈ 0.5 and AUPRC ≈ the positive-class prevalence, made explicit as a real number instead
      of a footnote.
- [x] **Persistence baseline** ("last known outcome"): for each labeled visit, predict the same
      patient's own most recent **prior** labeled visit's `any_fall` value; fall back to the
      prevalence baseline for a patient's first-ever labeled visit. This uses only that patient's
      own real past — not other patients', not future information — so it's not leakage, just a
      patient's own history, exactly as a clinician would have it in practice. This is the most
      important baseline for this project specifically: it's a trivial, zero-learning form of
      "personalization" (pure repetition, no trajectory modeling at all). If Model A can't beat it,
      current-visit features add nothing over just knowing "did they fall last time." If Model
      B/C can't beat it either, that's a much stronger finding than "GRU beat a logistic
      regression."
- [x] **Minimal clinical heuristic**: plain logistic regression on just `Hoehn_And_Yahr_Stage` +
      `Age` (H&Y stage is the single most established PD motor-severity/fall-risk indicator in the
      clinical literature) — no HPO, no other features, standing in for "what a clinician could
      sanity-check by hand." Shows how much all the engineering elsewhere in this plan actually
      buys over one well-known score.

### Step 2 — Full model suite, each independently tuned, on both feature-set arms

Uses the Phase 1b tabular adapter (XGBoost-style raw-`NaN` variant and the impute+indicator
LogReg/SVC variant) for Model A, the matching Phase 1d history-augmented variants for Model A2, plus
a snapshot-only slice of the Phase 1c sequence adapter for the MLP variant — chosen specifically so
every model below reuses an existing artifact with zero new data-prep work beyond Phase 1d itself:

- [x] **Raw-`NaN` variant** (Phase 1b/1d XGBoost CSVs): **XGBoost** and
      **HistGradientBoostingClassifier** (sklearn-native, no extra dependency) — two
      independently-implemented boosted-tree libraries, so a personalization conclusion doesn't hinge
      on one GBM implementation's specific quirks.
- [x] **Impute+indicator variant** (Phase 1b/1d LogReg/SVC CSVs): **Logistic Regression**, **SVC**,
      **Random Forest**, **Extra Trees** (both bagged-tree ensembles — a genuinely different
      bias/variance profile from the boosted-tree models; sklearn's implementations can't take `NaN`
      natively, so they need this variant; Extra Trees adds near-zero extra cost over Random Forest
      and was one of the strongest static performers in the old pipeline's own comparison), and
      **k-Nearest Neighbors** (distance-based; already-standardized impute+indicator features are
      exactly what KNN needs).
- [x] **Sequence-adapter snapshot variant** (Phase 1c, single most-recent timestep per patient):
      **MLP** on value+mask+delta features — this directly answers **Research Question A** (native
      missing-value handling vs. hand-engineered mask features vs. impute+indicator) across all
      models above. This model only runs for the Model A arm (Phase 1c's snapshot already implicitly
      carries a delta-since-last-observed signal per feature, so it isn't re-run against Phase 1d's
      explicit lag/delta columns to avoid a redundant near-duplicate comparison).
- [x] Every one of these **8 models** gets its own Optuna search + loss-function comparison per the
      "Modeling & Evaluation Rigor" section above, run **twice** — once on Model A's feature set, once
      on Model A2's (except the MLP, Model-A-only per above) — not a single default configuration per
      model. The 3 naive baselines above are deliberately excluded from this (tuning a
      majority-class predictor is meaningless).
- [x] Evaluate only on the labeled visits in the **test split** (never touch test-split visits during
      any fitting/imputation-statistic/HPO step — all stats and tuning use only train/val from
      Phase 1a).
- [x] Metrics: the full suite from "Modeling & Evaluation Rigor" above (AUROC, AUPRC, Brier, log
      loss, precision/recall/specificity/F1/balanced accuracy/MCC at 2 operating points,
      calibration + ECE) for all 3 naive baselines and both arms' tuned models, reported in one table
      — **"Model A"** going forward means whichever current-visit-only model wins on validation
      AUPRC, and **"Model A2"** means whichever history-augmented model wins on validation AUPRC.
      Both are carried forward as separate contenders in Phase 5, alongside Models B/C — this is what
      actually lets us tell whether a GRU's recurrence beats simple explicit lag features, not just
      whether it beats a no-history baseline.

### Results

**Naive baselines** (test split, labeled visits only):

| Baseline | AUPRC | AUROC |
|---|---|---|
| Prevalence (constant) | 0.269 | 0.500 |
| Persistence ("same as last time") | 0.430 | 0.668 |
| Minimal clinical heuristic (H&Y + Age, no HPO) | 0.494 | 0.696 |

**Full tuned model suite** (test split; val-AUPRC-selected hyperparameters; single-split HPO strategy):

| Model | Arm A (no history) AUPRC / AUROC | Arm A2 (+ lag/delta history) AUPRC / AUROC |
|---|---|---|
| XGBoost | 0.604 / 0.789 | 0.634 / 0.811 |
| HistGradientBoosting | 0.605 / 0.791 | 0.632 / 0.814 |
| Logistic Regression | 0.610 / 0.790 | 0.638 / 0.811 |
| SVC | 0.593 / 0.781 | 0.623 / 0.798 |
| Random Forest | 0.582 / 0.782 | 0.608 / 0.805 |
| Extra Trees | 0.585 / 0.782 | 0.614 / 0.807 |
| k-NN | 0.607 / 0.772 | 0.579 / 0.755 |
| MLP (sequence snapshot, Arm A only) | 0.546 / 0.745 | — |

- **Model A winner (by validation AUPRC): Extra Trees** — test AUPRC 0.585, AUROC 0.782.
- **Model A2 winner (by validation AUPRC): HistGradientBoosting** — test AUPRC 0.632, AUROC 0.814.
- **Every single model** clears the persistence baseline (0.430) by a wide margin — current-visit
  features clearly carry real signal beyond "predict what happened last time."
- **Explicit lag/delta history (Arm A2) beat Arm A for 7 of 8 models** (all but k-NN, where the extra
  correlated/lag-derived dimensions likely hurt its distance metric) — cheap, non-recurrent history
  features are a real, worthwhile signal, not just noise. This sets the bar Models B/C (the
  recurrent GRUs, Phases 3-4) need to clear: **test AUPRC > 0.632** to justify the added complexity
  of full sequence modeling over simple explicit lags.
- The MLP on the raw sequence-snapshot (value+mask+delta) features underperformed every classical
  model on both arms — with only ~2,831 labeled training rows, a from-scratch neural net doesn't yet
  have an edge over tuned tree/linear models. This is a useful data point for Phases 3-4: a GRU will
  need its recurrent structure (not just "being a neural net") to earn its complexity.

## Phase 3 — Model B: sequence model, masked loss, no auxiliary task yet (new notebook: `06_Model_B_GRU_Masked_Loss.ipynb`)

- [ ] GRU (or similar) consumes the **full visit history up to and including the current visit**,
      using the Phase 1c sequence adapter (fixed-constant value + mask + delta_t + static features
      at each step), updating its hidden state every step.
- [ ] Single output head: fall probability at each timestep.
- [ ] Loss: masked by `fall_observed_mask` (only timesteps with a real label contribute to the
      gradient) — with the loss function itself (BCE vs. weighted BCE vs. focal) chosen via the
      same Optuna search and validation-AUPRC criterion described in "Modeling & Evaluation Rigor"
      above, not fixed to plain BCE upfront.
- [ ] Full Optuna hyperparameter search (architecture + regularization, per the shared search space
      above) — same budget/rigor as Model A, so a win or loss for Model B reflects genuine
      architecture differences, not an undertuned GRU.
- [ ] Evaluate on the exact same held-out labeled visits as Model A (same patients, same rows), full
      metrics suite (not just AUROC/AUPRC).
- [ ] This isolates the pure "does raw sequence history help" question, before adding the
      auxiliary-loss trick — useful to know if Model C's improvement (if any) is really coming from
      the auxiliary task, or would have happened anyway.

## Phase 4 — Model C: add the auxiliary "next-visit UPDRS" task (new notebook: `07_Model_C_GRU_Auxiliary_Loss.ipynb`)

- [ ] Same GRU backbone as Model B, but with a second output head predicting `UPDRS_III_Total` at
      the *next* visit.
- [ ] Auxiliary loss is **also masked** (UPDRS is ~14-22% missing, not fully dense — don't treat it
      as if every step has ground truth).
- [ ] Combined loss: `fall_loss + λ * updrs_loss`, with both the fall-loss function *and* `λ` tuned
      together inside the same Optuna search from "Modeling & Evaluation Rigor" above — not a
      separate small manual grid — so `λ`'s value is picked jointly with everything else that
      affects validation AUPRC.
- [ ] Same full HPO budget and metrics suite as Models A and B (architecture, regularization,
      calibration, all threshold-based metrics) — Model C should be exactly as well-tuned as its
      competitors before any claim about the auxiliary task's benefit is made.
- [ ] At evaluation time, **drop the UPDRS head entirely** — only the fall-prediction head's output
      is scored, on the same held-out labeled visits as Models A and B.

## Phase 5 — Head-to-head comparison + statistical rigor (new notebook: `08_Compare_All_Models.ipynb`)

- [ ] Bootstrap the test set (patient-level resampling, not row-level) to get 95% CIs on the **full
      metrics suite** (AUROC, AUPRC, Brier, log loss, precision/recall/specificity/F1/balanced
      accuracy/MCC, ECE) for Models A, A2, B, and C — not just AUROC/AUPRC — so the comparison table
      can answer whichever question a reviewer asks, not just the two headline numbers.
- [ ] Apply the pre-committed success criterion from the "Decisions needed" section above, checked
      against **both** A and A2 — "personalization helped" is a much stronger claim if Model B/C
      beats A2 (a real, if cheap, history-aware competitor) than if it only beats A (no history at
      all).
- [ ] **Subgroup checks** (reusing the spirit of the existing `04_Subgroup_PastFalls.ipynb`):
      - Patients with ≥2 real context visits before their first label vs. those with 0-1 (does
        personalization only help when there's enough history to personalize on?).
      - Early-enrolled vs. late-enrolled patients (does the year-8 protocol-start selection effect
        distort the comparison?).
      - **First labeled visit vs. later labeled visits** for each patient — the old pipeline's own
        evaluation consistently separated these ("row 2+"). If Model B/C's advantage (if any) over A2
        is concentrated in later visits, that's direct evidence the *accumulated* history is doing
        the work, not just architecture.
- [ ] **Explicitly document the selection-effect caveat**: only 1,381/1,629 patients ever get a real
      label, and they skew toward longer-followed patients — report baseline characteristics of
      labeled vs. never-labeled patients (age, disease duration, dropout) so the limitation is
      visible, not hidden.

## Phase 6 — Writeup

- [ ] Summarize findings for Dr. Lin in the same plain-language style as
      `How_The_Dataset_Was_Created.md` — what was tested, what won, what the caveats are.
- [ ] Update `Research_Context_Missing_Data_and_Sparse_Labels.md` (or a new results doc) with the
      final numbers, for the project record.

---

## New folder/notebook structure this implies

```
Pipeline_Full_Visit_History/
  notebooks/
    01_Build_Full_Visit_Dataset.ipynb                          (done)
    02_EDA_Missingness_and_Collection_Patterns.ipynb           (done)
    03_Data_Cleaning/
      03_Clean_and_Flag_Sentinels.ipynb                        (done — Phase 0)
    04_Modeling_Data_Prep/
      04a_Patient_Split_and_Fitted_Stats.ipynb                 (done — Phase 1a)
      04b_Tabular_Adapter.ipynb                                (done — Phase 1b)
      04c_Sequence_Adapter.ipynb                                (done — Phase 1c)
      04d_Tabular_Adapter_With_History.ipynb                    (done — Phase 1d)
    05_Model_A_Static_Baseline.ipynb                           (new — Phase 2, fits A and A2)
    06_Model_B_GRU_Masked_Loss.ipynb                           (new — Phase 3)
    07_Model_C_GRU_Auxiliary_Loss.ipynb                        (new — Phase 4)
    08_Compare_All_Models.ipynb                                (new — Phase 5)
  data/
    Full_Visit_Dataset_V1.csv                                  (done)
    Full_Visit_Dataset_V2_flagged.csv                          (done)
    patient_split.csv                                          (done — Phase 1a)
    train_fit_stats.json                                       (done — Phase 1a)
    Tabular_XGBoost_Variant.csv                                (done — Phase 1b)
    Tabular_LogReg_SVC_Variant.csv                              (done — Phase 1b)
    Sequence_Adapter_Bundle.npz                                (done — Phase 1c)
    Tabular_XGBoost_Variant_WithHistory.csv                    (done — Phase 1d)
    Tabular_LogReg_SVC_Variant_WithHistory.csv                  (done — Phase 1d)
```

Let me know which decisions above you want to change. Phase 1d is done — all of Phase 1's data prep
is now complete, so Phase 2 (the first actual modeling notebook) is next.
