# Research Context: Modeling Choices for Missing Data & Sparse Targets in PD Fall Prediction

This document exists to give an AI research assistant (e.g. Gemini) enough context to help
brainstorm modeling approaches. It's not a request for code — it's background for a design
conversation about two specific open questions (see the bottom of this file).

---

## 1. Project goal

We're building a model to predict **fall risk in Parkinson's Disease (PD) patients** from
longitudinal clinical visit data, using the [PPMI dataset](https://www.ppmi-info.org/) (Parkinson's
Progression Markers Initiative) — a long-running, multi-site observational study that follows PD
patients (and controls) for up to ~15 years with repeated clinical assessments.

Beyond raw predictive accuracy, the specific research question we care about is:

> **Does personalization — adapting a model to an individual patient's own trajectory over time
> (e.g. via a learned, updatable patient-embedding vector) — improve fall-risk prediction compared
> to a population-level (non-personalized) model?**

The intended mechanism is something like: a small "warm-start" network proposes an initial
per-patient embedding from baseline/demographic features, and that embedding is then updated
("online-adapted") as each new real visit's data arrives for that patient — similar in spirit to
test-time adaptation / meta-learning approaches, or to a recurrent model's evolving hidden state.
A natural architecture family for this is GRU/RNN-style sequence models, but nothing is locked in.

## 2. Data source & structure

- **PPMI** provides ~15-20 separate CSV files ("instruments"), each corresponding to one clinical
  form/questionnaire (e.g. `MDS-UPDRS_Part_III`, `Montreal_Cognitive_Assessment`,
  `Determination_of_Freezing_and_Falls`, `Vital_Signs`, `Geriatric_Depression_Scale`, etc.).
- Each instrument has its own visit schedule. Visits are labeled with an `EVENT_ID` code (`BL`,
  `V01`...`V22`, `R01`...`R21` [remote visits, added later in the study], `U01`...`U06`
  [unscheduled], `SC`, `ST`, `PW`), **not** a single shared calendar timeline — the same real point
  in a patient's history can carry different `EVENT_ID` labels depending on how they were seen
  that round (in-clinic vs. remote vs. telephone vs. unscheduled).
- We construct one unified longitudinal table by: (a) filtering to the PD cohort (`COHORT == 1`)
  with a valid enrollment status, (b) building a "visit spine" of `(PATNO, EVENT_ID)` pairs with a
  canonical visit date (median date across all instruments recorded for that visit), (c) left-
  joining every instrument's time-varying features onto that spine, (d) attaching static/baseline
  features (demographics, diagnosis history) to every row for that patient.
- Current cohort: **1,629 PD patients, 17,047 total visit-rows** (median ~8 visits/patient, some
  patients followed 10-15+ years).

## 3. The dataset, as it currently stands (post-EDA, pre-cleaning)

We deliberately built the dataset to include **every real visit**, without dropping any row for
missing data and without imputing anything yet — the goal was to defer all cleaning/imputation
decisions until after empirically characterizing the missingness (see Section 4). Sentinel codes
in the raw PPMI data (e.g. `101` = "Unable to Rate" for a couple of UPDRS items, `2`/`4` =
"Unknown"/"Uncertain" for a couple of diagnosis-history fields) have also been **left raw/unflagged
for now** — they still need to be converted to explicit flags rather than treated as numeric
values, and haven't been yet.

Current shape: **17,047 rows × 40 columns**. Feature list and missingness:

| Feature | % missing | Notes |
|---|---|---|
| `Falls in past 12 months` (target) | 72.0% | Ordinal 0-4 fall-frequency scale (raw PPMI `FLNFR12M`); see Section 5 |
| `Freezing of gait in past 12 months` | 72.0% | Same collection schedule as the target |
| `Dopaminergic therapy started for participant` | 89.0% | Binary flag, rarely triggers |
| `Able to <7 mobility items>` + `able_weighted_score` | 72.2% each | Neuro-QoL mobility sub-items; near-perfectly collinear with each other (collected as one block) |
| `MoCA Total Score` | 52.4% | Cognitive screen |
| `BMI` | 51.9% | Computed from height/weight (merge_asof) |
| `Total Depression Score`, `lightheaded after standing`, `fainted` | ~47% each | GDS / SCOPA orthostatic items |
| `Postural_hypotension` | 33.6% | Only feature classified as genuinely "scattered" (not scheduled) |
| `MDS-UPDRS PartIV score` | 39.7% | Also "scattered" |
| `UPDRS_III_Total`, `Gait`, `Postural_Stability`, `Hoehn_And_Yahr_Stage` | 14.6-21.9% | Core motor exam, collected almost every visit |
| `MDS-UPDRS Part I Score`, `Daytime_Sleepiness`, `Urinary_Problems` | 5.4-10.7% | Very consistently collected |
| Static features (`SEX`, `RACE`, diagnosis history, `Age`, `Disease_Duration`, `FamilyHistory`) | 0-12.7% | Copied onto every visit row for that patient |

All numeric feature columns are stored as `float64` (or `int64` for a few always-present ones);
categorical fields (`RACE`) are strings. Nothing has been one-hot encoded, scaled, or imputed yet.

## 4. What we learned from the missingness/EDA notebook

We ran a dedicated EDA (before any cleaning) to characterize *why* things are missing, since PPMI's
missingness is not simple "missing completely at random" noise. Key findings:

- **Most missingness is structural, not random.** For most features, we could classify
  `(feature, EVENT_ID)` cells as "clearly administered" (≥80% present) or "clearly not
  administered" (≤20% present) at that visit type, with very few features falling into a genuinely
  "inconsistent" (20-80%) bucket. In other words, a blank is usually "this visit's battery didn't
  include this test," not "the test was skipped by accident."
- **We checked two axes of "when":** (a) by `EVENT_ID` (visit *type*), and (b) by real elapsed
  calendar time since each patient's own first visit (binned every 6 months), specifically to catch
  any case where PPMI's parallel visit tracks (in-clinic/remote/unscheduled) might hide a true
  calendar-time effect. The two views broadly agreed — no evidence of a hidden mid-study protocol
  change — except for one clear pattern: several self-reported instruments (falls, freezing, MoCA,
  GDS, SCOPA, Neuro-QoL mobility) are essentially never collected in the first 6 months for any
  patient, consistent with them not being part of the Screening/Baseline battery.
- **The target itself (`Falls in past 12 months`) has an unusual, non-stationary schedule**: it's
  only reliably (≥80%) administered from `EVENT_ID` `V15` onward — i.e. **~year 8 of follow-up**.
  Presence by year since first visit: ~18-33% in years 0-6, jumping to ~53-72% from year 7 onward.
  This looks like a genuine protocol-level addition/expansion partway through the study, not random
  noise. 15.2% of the 1,629 patients never have a single real recorded falls answer.
- **Real-world re-measurement cadence varies a lot by feature** — from every ~6 months (core motor
  exam) to every ~12 months (falls, MoCA, GDS) — and for the falls question specifically, the
  cadence (~12 months) almost exactly matches its own recall window ("in the past 12 months"), so
  consecutive *real* answers roughly tile the timeline with little overlap when the survey is
  actually given.
- We explicitly tested and decided **against** imputing the target itself by carrying the last real
  falls answer forward: it only reduces missingness from 72% to ~50%, the newly-filled visits carry
  answers that are on average ~7 months stale (some >2 years), and because fall risk is expected to
  *change* over the disease course, stale carry-forward risks systematically mislabeling exactly the
  outcome we care about. We concluded the target should stay as genuinely-observed-only, and that
  the *input features* (not the label) are where the richer, full-visit history should be used as
  context for a sequence model.

## 5. The target variable in detail

- Raw PPMI field: `FLNFR12M`, from `Determination_of_Freezing_and_Falls`. It's an **ordinal 0-4
  scale**: 0 = None, 1 = Rare falling, 2 = Occasionally (<1/day), 3 = ~daily, 4 = >daily. Currently
  kept raw (not binarized or re-binned) in our dataset.
- Only ~4,772 of the 17,047 visits (28%) have a real (non-missing) value, spread across 1,381 of
  1,629 patients (avg. 3.46 real-labeled visits per labeled patient, median 3, max 8).
- Of those 1,381 labeled patients, ~83% have at least 1 real *context* visit before their first
  labeled visit (i.e., some real history the model could have already seen); ~34% have ≥2 prior
  context visits; ~32% have ≥5. (Because the target mostly only starts at `V15`/year 8, patients
  enrolled early tend to have a lot of pre-label context; patients enrolled later have little.)

## 6. Prior/other modeling attempts (for context — not necessarily the direction we're committed to)

An earlier, separate evaluation pipeline (`Pipeline_Personalization_Eval/`) already tried to answer
"does personalization help?" using **row-independent** models (not sequence models): static
Logistic Regression / ExtraTrees / XGBoost / SVC as a baseline, versus "personalized" variants that
concatenate a patient's own history (or a linear/concatenated embedding) onto each row's features.
These all rely on conventional **train-only-fit imputation** (mean/mode fill statistics computed on
the training split, applied to fill gaps) and, implicitly, some form of encoding for categorical
fields. This works, but (a) requires committing to a specific imputation strategy per feature
before really knowing if it's the right one, and (b) is fundamentally row-independent — it doesn't
naturally use a full, variable-length patient trajectory the way a true sequence model would, and
doesn't have a clean way to include a visit in training only as *context* without a label at that
same row.

## 7. The two things we want to research further

We are now trying to explore two related but distinct architectural questions, ideally *without*
having to commit to hand-designed imputation or one-hot encoding, and without discarding rows just
because a specific visit lacks a target label. We are NOT looking for a specific pre-decided
answer — we want to research and discuss the actual state-of-the-art / tradeoffs.

**Question A — Models/approaches that natively tolerate missing feature values.**
Given the feature-level missingness described in Section 3 (ranging from ~5% to ~89% depending on
the feature, much of it structural rather than random), what modeling approaches can consume the
data with **missing values left as-is** — i.e., without manual imputation (mean/median/mode fill,
regression imputation, etc.) and without one-hot encoding categorical/ordinal fields — while still
producing well-calibrated predictions? We're aware that some tree-based methods (e.g. XGBoost,
LightGBM) have native missing-value handling, and that some deep learning approaches use learned
missingness embeddings, masking channels, or attention-based mechanisms that explicitly encode
"this value is absent" as information (as opposed to just filling in a number and hoping the model
figures it out). We want a broader survey of what's out there, particularly for **longitudinal /
sequential clinical data**, and the tradeoffs of each relative to traditional impute-then-model
pipelines.

**Question B — Training a sequence model when the target is only present at a subset of
timesteps.** Since only ~28% of visits have a real target value (Section 5), and we don't want to
throw away the other 72% of visits (they're valuable context for personalization — see Section 1),
how should a sequence model (GRU/RNN/Transformer/etc.) be trained so that every visit still
contributes to updating the model's internal state / patient representation, but the supervised
loss is only computed at the timesteps where a real label exists (i.e. some form of masked loss)?
We want to understand: how this is typically implemented, what pitfalls exist (e.g. does an
extremely sparse, late-arriving label per patient starve the recurrent state of gradient signal?
Does it matter that our label only starts appearing ~8 years into most patients' timelines?), and
whether there are better-suited architectures/paradigms than plain masked-loss GRUs for this
specific "long context, rare/late supervision" setting (e.g. semi-supervised sequence approaches,
auxiliary self-supervised objectives on the unlabeled steps, survival-analysis-style framings,
etc.).
