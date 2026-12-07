# How the Modeling Dataset Was Created — Technical Deep Dive

This is the full technical version of the dataset-creation writeup, kept for the engineering
side of the team. For a short, non-technical summary suitable for sharing with clinical
collaborators, see `How_The_Dataset_Was_Created.md` in this same folder.

This document explains, in simple terms with a real worked example, how the raw PPMI download
gets turned into the table our models train on. It also digs into why each patient currently
ends up with only ~3 visits on average, and lays out concrete options for extending each
patient's history now that we have direct access to the full PPMI dataset.

> Source pipeline: `Pipeline/notebooks/01_Longitudinal_Feature_Extraction.ipynb` →
> `02_NaN_Analysis.ipynb` → `03_Feature_Engineering.ipynb`
> Final table used for modeling: `Pipeline/data/Longitudinal_Final_Data_V4_engineered.csv`
> (2,566 visit-rows across 927 patients)
>
> This is the current/active pipeline built by a coworker, and supersedes the older
> one-row-per-patient approach in `Archive/Model_Development.ipynb`.

---

## 1. The big picture

PPMI does **not** give you one clean CSV. It gives you ~17 separate CSV files (one per
clinical instrument), each with its own visit codes and its own schedule. Building our dataset
means answering: *"for patient X, what did we know about them on each date, and what happened
to them 12 months later?"*

```
Raw PPMI CSVs (17 tables, 1 per instrument)
        │
        ▼
①  Cohort filter        → keep only diagnosed PD patients, still actively followed
        │
        ▼
②  Canonical visit date  → merge instrument dates into one timeline per patient/visit
        │
        ▼
③  Attach the target     → keep visits where the Falls/Freezing survey was completed
        │
        ▼
④  Merge features        → attach static (demographics, diagnosis) + time-varying
        │                    (motor, cognition, mood, autonomic, vitals) features
        ▼
⑤  Build the label       → "did the patient fall in the *next* visit's 12-month window?"
        │
        ▼
⑥  Quality gates         → require an annual-spaced follow-up + ≤50% missing clinical data
        │
        ▼
⑦  Impute + engineer     → 3-tier imputation, deltas, sentinel-value cleanup
        │
        ▼
Final modeling table (Longitudinal_Final_Data_V4_engineered.csv)
```

---

## 2. Worked example: Patient `3010`

Here is exactly what happens to one real patient's records.

### Step ①–② Raw data across instruments (excerpt)

**UPDRS-III (motor exam) — done almost every clinic visit:**

| EVENT_ID | Date | Motor score (NP3TOT) | Disease stage (NHY) |
|---|---|---|---|
| BL | 06/2011 | 19 | 2 |
| V01 | 09/2011 | 23 | 2 |
| V04 | 06/2012 | 31 | 2 |
| ... | ... | ... | ... |
| V22 | 06/2026 | 44 | 2 |

*(Patient 3010 has 24 UPDRS-III exams spanning 2011–2026 — 15 years of follow-up!)*

**MoCA (cognition) — done at roughly every other visit:**

| EVENT_ID | Date | MoCA score |
|---|---|---|
| SC | 05/2011 | 26 |
| V04 | 06/2012 | 26 |
| V08 | 09/2014 | 28 |
| ... | ... | ... |
| V22 | 06/2026 | 30 |

**Falls/Freezing survey (this is where our *target* comes from) — only added to this
patient's protocol starting in 2019:**

| EVENT_ID | Date | Falls in past 12mo (FLNFR12M) |
|---|---|---|
| V15 | 07/2019 | 2 (yes, multiple) |
| V17 | 05/2021 | 1 (yes) |
| V18 | 06/2022 | 2 |
| V19 | 06/2023 | 0 (no) |
| V20 | 07/2024 | 1 |
| V21 | 06/2025 | 2 |
| V22 | 06/2026 | 2 |

The pipeline computes a **canonical date** per visit by taking the median date across all
instruments collected for that `PATNO` + `EVENT_ID` (rounds to the nearest day). This absorbs
the fact that the doctor's exam, the cognitive test, and the vitals check are usually done
within a day or two of each other, but not on the exact same timestamp.

### Step ③–⑤ Attaching the target and building the label

The model needs the fall survey at the *current* visit (as a predictor) **and** at the *next*
visit (as the label). So the row for **V18 (06/2022)** looks like:

| Feature (from V18) | Value | → | Label (from V19, the next visit) |
|---|---|---|---|
| Falls in past 12 months | 2 | | Falls in next 12 months = **0** |
| UPDRS-III total | 34 | | (gap to next visit = 12.0 months ✅ within window) |
| MoCA | 25 | | |
| Hoehn & Yahr stage | 2 | | |

This row is **kept** because the gap to the next visit (V18 → V19) is 12 months — inside the
required **9–15 month "annual" window**. A row like **V15 → V17** (07/2019 → 05/2021, a 22-month
gap) is **dropped**, because we can't be confident that "falls in the next 12 months" still
means the same thing over a 22-month gap.

### Final result for this patient

Out of 7 raw fall-survey visits (V15, V17–V22), only **5 rows survive** into the modeling table
(V17, V18, V19, V20, V21) — matching `TOTAL_VISITS = 7`, `VISIT_NUM` 2–6 for `PATNO 3010` in the
final CSV. V15 is dropped (next gap too long) and V22 is dropped (no future visit to compute a
label from).

---

## 3. Why patients only have ~3 visits on average — the funnel

Re-running the pipeline's logic stage-by-stage on the raw downloads shows exactly where rows
and patients get filtered out:

| Stage | What happens | Rows | Patients |
|---|---|---:|---:|
| ⓪ Cohort filter | Diagnosed PD, still enrolled/completed/deceased | – | 1,326 |
| ① Canonical visit-events | Any instrument, any visit | 13,858 | 1,326 |
| ② Requires completed Falls/Freezing survey | | 4,410 | 1,245 |
| ③ Requires ≥2 such visits (a label is possible) | | 4,153 | 988 |
| ④ Requires next visit in 9–15 month window **and** ≤50% missing clinical data | | **2,566** | **927** |

**The single biggest drop happens at step ②** (13,858 → 4,410 rows): the Falls/Freezing survey
simply isn't administered every visit. For comparison, this same cohort has a **median of 6
(up to 28!) UPDRS-III motor exams** per patient over up to 15 years — but only a **median of ~4
Falls/Freezing surveys**, and after the 9–15 month spacing + completeness rules, that drops
further to a median of **3 usable rows per patient**.

In short: **it's not that PPMI lacks long-term data on these patients — it's that our current
target variable (the Falls/Freezing survey) is the sparsest instrument in the pipeline, and we
build the whole visit spine around it.**

---

## 4. How to get a longer history per patient

Since you have access to the full PPMI dataset, here are concrete, increasingly ambitious ways
to extend history, roughly ordered by effort:

### A. Stop letting the sparsest instrument define the visit spine
Currently a visit only "exists" in our table if the Falls/Freezing survey was filled out. Instead,
build the spine from a denser instrument (e.g. UPDRS-III, which fires almost every visit) and
**carry the most recent known fall-survey value forward** as a feature, with a
`months_since_last_fall_survey` flag. This alone could roughly double usable visits per patient
(median 6 UPDRS-III visits vs. median 3 in the current table), at the cost of the label
sometimes referencing an older fall-survey response.

### B. Relax or reframe the fixed 9–15 month labeling window
The hard 9–15 month cutoff throws away perfectly good longitudinal signal just because the gap
was, say, 20 months. Two options:
- **Widen the window** (e.g. 6–18 months) and add `months_to_next_visit` as a model feature/weight
  so the model itself learns to discount unusually long gaps.
- **Reframe as time-to-event / discrete-time hazard modeling** ("will the patient fall before
  their next assessment, whenever that is?") instead of a fixed 12-month binary target. This
  uses *every* visit gap, not just annually-spaced ones, and is a very natural fit for the
  NME/GRU personalization models already used in this project.

### C. Pull in PPMI tables that are already downloaded but not yet merged
`Data/download/` already contains `MDS_UPDRS_Part_II__Patient_Questionnaire_01Jul2026.csv`, which
is **not** currently merged into `01_Longitudinal_Feature_Extraction.ipynb`. Since it's collected
on the same annual cadence as UPDRS-III, adding it increases both feature richness and the
chance a visit passes the ≤50% missing-clinical-data gate (fewer rows dropped at step ④).

### D. Pull additional PPMI modules not yet downloaded
Since you can query the full PPMI dataset directly, these are collected on the *same* annual
clinic schedule and would add density "for free" without needing new merge logic beyond what
already exists:
- **Concomitant Medications / LEDD** (Levodopa Equivalent Daily Dose) — logged at nearly every
  visit; strong signal for disease progression and treatment response.
- **Modified Schwab & England ADL Scale**, **Epworth Sleepiness Scale**, **REM Sleep Behavior
  Disorder Questionnaire** — same visit cadence as UPDRS.
- **Other cognitive batteries** (Symbol Digit Modalities, HVLT, Semantic Fluency, Letter-Number
  Sequencing, Benton Judgment of Line Orientation) — richer cognition signal, same visit cadence.

### E. Tap into higher-frequency data sources within PPMI
For genuinely denser *time* sampling (not just denser features per visit), look at:
- **PPMI Online** — a separate, self-service data section on the same LONI download portal
  (no new data use agreement needed). It includes a dedicated **"History of Falls: Surveillance"**
  form, administered roughly **every 3 months** per PPMI Online's published Schedule of
  Activities — far denser than the clinic-based falls survey. PPMI Online uses its own
  `OLxx`-style `EVENT_ID`s (distinct from Clinical's `V01/BL/SC`) and its own data
  dictionary/codebook — download these from the same "Study Docs" page, and treat it as a
  parallel timeline joined only on `PATNO`, not `EVENT_ID`. Note PPMI Online includes both
  "Parkinson's" and "Non-Parkinson's" (prodromal/healthy) participants, so it needs its own
  cohort filter, and patient overlap with our current Clinical cohort should be checked before
  relying on it.
- **Wearable/mobile sensor data** (Verily Study Watch, smartphone-based active tests in PPMI) —
  near-continuous accelerometer and gait data, directly relevant to mobility decline and fall
  risk, and a natural high-frequency companion series to the coarse annual clinical visits.

### F. Use a soft/proxy label to salvage otherwise-dropped visits
For visits where the explicit Falls/Freezing survey wasn't completed but a motor exam was, the
UPDRS-III postural-instability/gait items (already merged as `Gait`, `Postural_Stability`) could
serve as a weak proxy label to retain more rows, especially useful for pre-training or
semi-supervised approaches, while keeping the true survey-based label for final evaluation.

---

## 4.1 Deep dive: safely decoupling "history" from "labels"

This is the single highest-leverage fix from Section 4A, worked out in detail because it needs
to be done carefully in a medical dataset — you can freely extend *feature history*, but you can
never fabricate or backdate the *target*.

### The core idea

Right now, a row only exists if the visit satisfies **both**:
1. A clinical instrument was recorded that day (feature side), **and**
2. The Falls/Freezing survey was completed that day **and** at a validly-spaced future visit (label side)

These are two different questions. Decoupling them means: build the visit spine from *any*
recorded instrument (dense), and only attach a label where the fall survey genuinely allows one
(sparse). A row with no valid label isn't discarded — it just isn't used to compute loss.

### The numbers this unlocks

| Spine definition | Median visits/patient | Max visits/patient |
|---|---:|---:|
| Current pipeline (requires a completed fall survey) | 3 | 8 |
| **Any real clinical instrument recorded that visit** | **8** | **31** |

For patient 3010 specifically: 7 candidate rows today → **27 real, clinically-measured visits**
usable as history, of which 7 still carry a genuine fall-survey label.

### Non-negotiable correctness rules

1. **Build the spine from a dense instrument** (e.g. UPDRS-III, or "any instrument" canonical
   date) instead of the fall survey.
2. **Keep only real, measured values per visit.** If an instrument wasn't administered that day,
   leave it `NaN` — never guess or interpolate a clinical score into existence.
3. **Only attach a label where a real fall survey exists at a validly-spaced future visit.**
   Unlabeled rows get `label = NaN` and are excluded from the loss/metric computation — they are
   *not* deleted from the sequence.
4. **Never forward-fill the target.** Forward-filling a *feature* (e.g., "last known MoCA = 27,
   recorded 14 months ago") is legitimate as long as it's paired with a
   `months_since_last_assessment` recency flag. Forward-filling the *fall outcome itself* would
   fabricate ground truth that was never observed and must not be done.
5. **Preserve strict temporal ordering.** A row may only use information recorded on or before
   its own date — this constraint doesn't change just because the sequence got longer.

### Important correction: this only pays off with the right model architecture

**This is the crux of it, and it's worth being explicit: if the final training step still
filters down to "rows with a valid label," the training set is the same size regardless of how
long the history is.** Extending history is not a free lunch — it only helps if the model
architecture actually *uses* the extra history before that filtering happens.

Checking what's actually implemented in this codebase today (`Pipeline/notebooks/05` through
`10`):

- **`05_Baseline_Models.ipynb`** — Logistic Regression, XGBoost, Extra Trees, SVC. Every row
  (one patient-visit) is treated as an **independent, static sample**. There is no mechanism for
  one row to "see" another row's history.
- **`06`–`10` (Personalized models)** — `SimplePersonalizedModel`, `ConcatPersonalizedANN`,
  `FiLMPersonalizedANN`, `NeuralGAMPersonalizedModel`, etc. These personalize predictions with a
  **per-patient embedding/ID**, but they are still feed-forward networks scoring **one visit-row
  at a time** — not recurrent models that process a sequence.
- **No GRU/RNN/LSTM currently exists in this repo.** A code comment in `10_Embedding_Init_Bakeoff.ipynb`
  explicitly notes that RNN/GRU is a *separate, not-yet-built* study
  ("*This notebook deliberately does not re-bake Concat vs FiLM (09) or RNN/GRU — keep those
  separate*"). The "GRU" mentioned in `Methods_and_Data_Processing.md` describes an intended
  future model family, not something currently trained.

So, concretely, there are two different ways to act on Section 4's idea, and only one of them is
available today without new architecture work:

| Approach | Does it change final training set size? | Buildable today? |
|---|---|---|
| **A. Feature enrichment** (below) | No — same labeled rows, richer features | ✅ Yes, drop-in change to `01_Longitudinal_Feature_Extraction.ipynb` |
| **B. Sequence modeling** (GRU/RNN with masked loss) | No — but each labeled prediction is conditioned on much more real history | ⚠️ Requires building a new model family from scratch |

### A. Feature enrichment (works with the *existing* row-independent models, no new architecture)

Even though the final row count for `05`–`10` won't change, the dense history can still make
**each of those same rows more accurate**, because several engineered features currently use the
*previous labeled row* as "the last visit" when it should use the *previous real clinical visit*:

- `UPDRS_III_Delta`, `MoCA_Delta`, `HY_Delta`, `Mobility_Delta` are currently computed against
  whatever the prior *fall-survey* visit was — which, per patient 3010, could be a jump of 22+
  months. Computed against the prior *real UPDRS-III visit* instead, these deltas reflect a
  genuine, much shorter interval and are less noisy.
- New features become possible with the fuller history: `n_real_visits_to_date`,
  `avg_UPDRS_III_slope_last_3_visits`, `months_since_diagnosis_at_first_recorded_symptom`, etc.
- None of this adds rows or touches the target — it only makes the existing labeled rows more
  informative to `05`–`10`'s existing models. This is low-risk and immediately actionable.

### B. Sequence modeling (only if/when a GRU-style model is actually built)

This is the pattern described in Section 4's original framing, and it's still worth pursuing —
but as a *separate, future modeling effort*, not a tweak to the current pipeline: feed a
recurrent model the **full real sequence** of visits per patient (masking instruments that
weren't given that day), and **backpropagate loss only at the time steps that have a genuine
fall-survey label**. There, the number of *labeled* training targets is the same as today, but
each prediction is conditioned on a hidden state built from far more real visits — which is a
different, real benefit that row-independent models structurally cannot take advantage of.

#### Why a recurrent model doesn't need a label at every step (worked example)

Patient 3010's real timeline has 25 recorded visits, but only 7 ever have a fall-survey label:

| Visits | Date range | Has a fall-survey label? |
|---|---|---|
| SC, BL, V01–V14 (18 visits) | 2011 – 2018 | ❌ No |
| V15, V17, V18, V19, V20, V21, V22 (7 visits) | 2019 – 2026 | ✅ Yes |

A recurrent model (e.g. a GRU) walks through visits in order, updating a hidden state
`h_t = GRU_cell(h_{t-1}, x_t)` at **every** visit using whatever real features exist that day —
labeled or not. The label is only needed where the **loss** is computed, not where the hidden
state is updated:

```
loss = Σ_t  mask_t · loss_fn(prediction_t, label_t)     # mask_t = 1 only at V15, V17–V22
```

The 18 unlabeled visits (2011–2018) never contribute a loss term directly, but they still matter
because:
1. They **shape the hidden state** used to make the 2019–2026 predictions — the model's
   prediction at V18 is conditioned on the patient's real 11-year motor/cognitive trajectory, not
   just their most recent labeled visit.
2. **Backpropagation through time** sends gradient correction back through those unlabeled steps
   too, since they sit on the computational path that produced a labeled prediction — so the
   network learns to extract useful signal from them even though they were never individually
   "graded."

This is precisely what row-independent models (`05`–`10`) cannot do: an unlabeled row has no
hidden state and no forward chain to contribute to, so it is simply discarded. That's the real,
structural reason history-extension only pays off once a recurrent (or otherwise sequence-aware)
architecture exists.

### 4.1.1 Does any of this actually help *this project's* personalization objective?

This project's central question (per `Pipeline_Personalization_Eval/`) is whether a **per-patient
embedding `e_p`, adapted online**, improves fall prediction over static (non-personalized) models.
It's worth being precise about whether dense-history extension helps *that specific mechanism*,
because the honest answer is: **not automatically.**

**How personalization currently gets its training signal** (from `06_Personalized_Linear_Model.ipynb`
and `09_Personalized_ANN_WarmStart.ipynb`): at test time, for each visit `v` in order, the model
predicts using the current `e`, and then takes **one SGD step on `e` using the observed fall label
`y_v`**:

```
e ← e − η · ∇_e Loss(ŷ_v, y_v)
```

This step requires a real label at that visit. **Unlabeled visits give zero gradient to `e`** —
personalization's update rule is not a passively-accumulating hidden state like a GRU; it is a
parameter that only moves when it is graded. So simply extending the dataset with feature-only
visits (Section 4.1) does not, by itself, give the online-adaptation loop more updates to work
with — it hits the same sparse-label bottleneck from a different angle.

This lines up exactly with `documents/report/Progress_Update_Personalization_Eval.md`, which
already diagnosed the top likely reason personalization hasn't beaten static models as:

> *"Short within-patient histories — often only 1–2 online updates of e before evaluation"*

**Where dense history genuinely could help — but only by changing the mechanism, not just the data:**

1. **A richer warm-start network.** `g_φ(x₀)` currently proposes the initial embedding `e₀` from
   only the patient's *first labeled* visit. If it instead encoded the patient's *entire* real
   history (motor/cognition/medication trends across all real visits, including unlabeled ones)
   into `e₀`, the starting point would need far less online correction — directly compensating
   for having only 1–2 update steps afterward.
2. **Auxiliary dense self-supervision for `e`.** Instead of updating `e` only via the sparse fall
   label, also update it at every real visit using an always-available continuous signal (e.g.
   "predict this patient's own next UPDRS-III/MoCA score"). This gives `e` many real gradient
   updates grounded in that specific patient's repeated measurements, even though only a few of
   those visits ever have a true fall outcome. The final fall-prediction head would still be
   trained/evaluated only on real labels.

Both routes are medically safe (no label fabrication) and directly attack the diagnosed
bottleneck — but they require **redesigning what drives `e`**, not just handing the existing
notebooks a longer dataframe.

**Honesty check:** the same progress report also lists a second, independent possible cause —
*"limited residual signal for the embedding after a good global model has already used x."* If
that's the real explanation, dense-history redesign would not fix it: personalization could still
fail to beat static models simply because the clinical features already explain most of what's
explainable, with little left over for `e_p` to capture. Implementing the redesign above is
valuable precisely because it lets you tell these two explanations apart — it is a genuine,
worthwhile experiment, not a guaranteed improvement.

---

## 5. Quick reference: what's already in the pipeline vs. what's untapped

| Category | Currently used | Available but unused |
|---|---|---|
| Motor | UPDRS I, III, IV | **UPDRS II** (downloaded, not merged) |
| Cognition | MoCA | SDMT, HVLT, Semantic Fluency, Benton, LNS |
| Mood/Behavior | GDS (depression) | — |
| Autonomic | SCOPA-AUT items, postural hypotension | full SCOPA-AUT |
| Medication | Dopaminergic therapy initiation (yes/no) | **LEDD / Concomitant Medications log** |
| Sleep | — | Epworth Sleepiness Scale, RBD Questionnaire |
| Functional | Neuro-QoL mobility | Modified Schwab & England ADL |
| Sensor/remote | — | PPMI Online, wearable/mobile sensor data |

---

## 6. Other Parkinson's cohorts under consideration

| Dataset | What it is | Size (PD) | Visit/follow-up cadence | Fall-specific data | Access |
|---|---|---|---|---|---|
| **PPMI (current)** | MJFF-funded, deep clinical phenotyping | ~1,300 | Annual clinic visits, up to 15 yrs | Clinic-based "Determination of Freezing & Falls" — every 1-2 years | Already have it |
| **AMP-PD** | Harmonizes PPMI + PDBP + BioFIND + HBS + LBD + LCC + STEADY-PD3 + SURE-PD3 | ~10,900 total (all cohorts) | Inherits each cohort's cadence; harmonization keeps only variables common to *all* 8 cohorts | UPDRS single-item fall-frequency scale (coarser, but every visit) | Free registration + Data Use Certification, BigQuery/Workbench access |
| **PDBP** | NINDS-funded biomarkers program | ~2,500–4,300 (PD + related disorders + controls) | Every 6–12 months, 5+ years | Dedicated "History of Falls (Baseline)" + "History of Falls Part 2 (Surveillance)" CDE forms | PDBP Data Access Committee application + Data Use Certification (up to 12-month embargo for non-PDBP investigators) |
| **LuxPARK** | Luxembourg nationwide monocentric cohort | ~800 PD + 800 controls/atypical parkinsonism | Annual (PD), avg. 8-year follow-up | Falls tracked at each visit + objective wearable gait sensors during Timed-Up-and-Go | Direct request to CHL/University of Luxembourg — no open self-service portal |
| **Parkinson@Home** | Radboud University digital biomarker validation study | 25 PD + 25 controls | Not longitudinal — 1-2 recording sessions per patient (~1hr each) | No annual/multi-year fall outcome | Open access (Radboud Data Repository) |

**Recommendation ranking:**
1. **PPMI Online falls-surveillance data** — lowest effort, no new access barriers, same instrument
   family, plugs directly into the existing pipeline (see Section 4E).
2. **PDBP / AMP-PD** — best fit if PPMI Online is too thin for this cohort; PDBP's falls form is
   tied to a denser 6–12 month cadence, and AMP-PD would let us pool PDBP with existing PPMI
   patients. Requires DAC access to verify per-patient falls-form counts before committing.
3. **LuxPARK** — attractive for the objective wearable-gait angle, but a less standardized access
   process; treat as a longer-term option.
4. **Parkinson@Home is not a fit for this project's current objective** — no multi-year fall
   outcome and not longitudinal at the visit level our personalization mechanism needs.
