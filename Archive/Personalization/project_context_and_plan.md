# Fall Risk Prediction in Parkinson's Disease — Project Context & Plan

---

## 1. What the Current Model Does

The existing pipeline builds a fall risk classifier for Parkinson's Disease patients using the PPMI dataset.

### Data Structure

Every source file (MoCA, UPDRS, GDS, Gait scores, BMI, etc.) is **collapsed into a single value per patient** before being merged together. For example:

| Source | How it gets collapsed |
|---|---|
| MoCA (cognitive score) | Forward-fill then take last row per patient |
| Depression (GDS) | Take maximum score across all visits |
| UPDRS Part IV | Take maximum score across all visits |
| Gait / Postural Stability | Take latest non-null value per patient |
| BMI | Take most recent valid measurement |

The final output is `Final_data1.csv`, where **each row represents one patient** — all their visit history compressed into a single sample/observation.

```
PATNO | Age | MoCA | Gait | BMI | Depression | Falls | ...
3001  |  72 |  24  |   2  |  26 |     3      |   1   | ...
3002  |  68 |  21  |   3  |  28 |     7      |   0   | ...
```

### Model Architecture

The current pipeline uses a **two-stage model**:

- **Stage 1 — Random Forest:** Predicts binary fall / no-fall. Tuned with a 6:1 false-negative penalty (missing a faller is much worse than a false alarm).
- **Stage 2 — Linear SVC:** Only runs on patients predicted as fallers by Stage 1. Distinguishes between *occasional fallers* (class 1) and *frequent fallers* (class 2).

### Feature Set

> Years since diagnosis, Age, Postural instability at dx, Rigidity at dx, Dopaminergic therapy status, MoCA score, Freezing of gait, Lightheadedness, Fainting, 7× Neuro-QoL mobility items (Gaussian-weighted into a composite score), Depression score, UPDRS Part IV, UPDRS Part I, BMI, Daytime sleepiness, Urinary problems, Gait score, Postural stability, Hoehn & Yahr stage, Postural hypotension.

---

## 2. The Personalization Framework

The personalization framework adds **patient-specific embeddings** on top of a standard logistic model. 

```
prediction = sigmoid( W·x  +  U·e_p  +  b )
```

Where:
- `W`, `U`, `b` — global weights learned from all patients (shared)
- `x` — the feature vector for a specific visit
- `e_p` — a learned embedding vector **unique to each patient**, updated as new visits arrive

### How it works in three steps

**Step 1 — Training:** All visits from all patients are pooled together. The model learns global weights `W`, `U`, `b` AND one embedding `e_p` per patient simultaneously.

**Step 2 — Testing on a new patient:**
1. Initialize the new patient's embedding `e_E = [0, 0]`
2. Use **visit 1** data → update `e_E` via gradient descent (warm-up only, no prediction evaluated)
3. Use updated `e_E` + **visit 2** data → make a prediction, evaluate it, update `e_E` again
4. Use updated `e_E` + **visit 3** data → make a prediction, evaluate it

**Step 3 — Comparison:** Compare personalized model (uses `W + U·e_p`) against non-personalized baseline (uses `W` only, or the current RF model) — evaluated on visits ≥ 2.

The key insight: **the embedding accumulates each patient's history.** It gets smarter with every visit.

---

## 3. Why the Current Model Cannot Support Personalization

The fundamental mismatch is structural, not a bug that can be patched.

### The current data shape vs. what personalization needs

| | Current Pipeline | Personalization Framework |
|---|---|---|
| **Rows per patient** | 1 (all visits collapsed) | Multiple (one row per visit) |
| **Visit sequence** | Lost | Required |
| **Training signal** | Static snapshot | Sequential updates across visits |
| **Test-time logic** | Predict on one row | Warm up on v1, predict v2, v3... |
| **Patient identity** | Not tracked after merge | Tracked across every row |

### What would actually happen if you tried

If you tried to run the personalization framework on top of `Final_data1.csv`:

1. You initialize `e_E = [0, 0]` for a new patient
2. You use their **one row** to update `e_E` (warm-up)
3. You go to predict on visit 2... **there is no visit 2.** The data doesn't exist.
4. There is nothing to evaluate. The framework collapses.

Even if you managed to fit the global weights `W`, `U`, `b` during training, the embeddings would only ever see one data point per patient — they'd just memorize a static snapshot rather than learning any patient trajectory. The entire value of the personalization approach (adapting to how a patient changes over time) would be gone.

---

## 4. What Needs to Be Done First

Before implementing personalization, the data pipeline must be rebuilt from scratch to produce a **longitudinal dataset** — multiple rows per patient, one per visit.

### Target data structure

```
PATNO | EVENT_ID | INFODT   | Age | MoCA | Gait | BMI | Falls | ...
3001  |    BL    | 02/2011  |  62 |  27  |   1  |  25 |   0   | ...
3001  |    V04   | 03/2012  |  63 |  26  |   2  |  25 |   0   | ...
3001  |    V06   | 02/2013  |  64 |  24  |   2  |  26 |   1   | ...
3002  |    BL    | 04/2011  |  57 |  29  |   1  |  28 |   0   | ...
3002  |    V04   | 05/2012  |  58 |  28  |   1  |  28 |   0   | ...
```

### Rebuilding plan (seven phases)

| Phase | What it does |
|---|---|
| **1. Patient cohort selection** | Filter to PD cohort, enrolled/complete/deceased, same as current |
| **2. Visit spine** | Build a master table of all (PATNO, EVENT_ID, INFODT) combinations — this becomes the skeleton every feature joins onto |
| **3. Static features** | Extract once per patient: demographics, diagnosis history, family history, dominant side |
| **4. Visit-level features** | Extract per visit: MoCA, GDS (with correct reverse-scoring), UPDRS III/IV, Gait, Postural Stability, BMI, Neuro-QoL, SCOPA |
| **5. Target variable** | Join FLNFR12M (falls not related to freezing, past 12 months) at the correct visit — no collapsing, no 3-year window mismatch |
| **6. Temporal train/test split** | Split by time (e.g., visits before year X = train, after = test) rather than random split — prevents data leakage |
| **7. Validation** | Confirm ~8,000 rows, ~1,500 unique patients, 3–8 visits per patient, target distribution looks reasonable |

### Known issues in the current pipeline to fix during rebuild

- **Zero-imputation** for missing MoCA and BMI values — clinically misleading, replace with proper median/forward-fill strategies
- **Target window mismatch** — the current code selects rows based on a 3-year window but the outcome question (`FLNFR12M`) asks about the **past 12 months** only
- **Hardcoded BMI outlier replacement** — values >123 are replaced with `25.05736` with no documented justification; use a calculated median instead
- **No temporal splitting** — random train/test split allows future data to leak into training
- **Target column rename** in `NewFeatures.ipynb` silently relabels a 12-month variable as 36-month without changing the underlying data

---

## 5. Summary

```
Current state:   1 row per patient  →  static RF/SVM classifier
                                              ↓
                              cannot support personalization

What's needed:   1 row per visit   →  longitudinal dataset
                                              ↓
                              personalization framework becomes feasible
                                              ↓
                   train global W, U, b + per-patient embeddings e_p
                                              ↓
                   at test time: warm up on early visits, predict on later ones
                                              ↓
                   compare against non-personalized baseline on visits ≥ 2
```

The longitudinal pipeline rebuild is not a detour — it is the direct prerequisite for implementing what the professor has proposed.

---

*Last updated: May 2026*
