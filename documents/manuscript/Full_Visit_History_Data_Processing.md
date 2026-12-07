# Methods: The Full-Visit-History Data Pipeline

## 1. Motivation for a Full-Visit Rebuild

The previous pipeline anchored every visit to the falls questionnaire, applied a ≥2-visit gate per
patient, and dropped rows with more than 50% missing clinical features. This produced a clean but
severely stripped cohort — **2,566 visits across 927 patients**, a median of only **3 visits per
patient**. Because most PPMI patients are seen far more often than the falls survey alone
suggests, this discarded the majority of each patient's real, recorded clinical history before any
modeling began, and made every later personalization/sequence-modeling experiment data-starved by
construction rather than by any real limitation in PPMI itself.

This pipeline (`Pipeline_Full_Visit_History/`) was built from scratch to test whether that
stripping was actually necessary, under one governing principle: **every real, recorded visit is
kept, and every gap in the data is left as a genuine, informative gap** — not filled in, not
guessed, not silently dropped — until a specific, documented modeling decision requires otherwise.
Missingness itself (e.g., "this visit didn't include a motor exam") is treated as potentially
meaningful information about the patient's care pattern, not as a nuisance to be imputed away
before anyone looks at it.

## 2. Study Population and Cohort Definition

Source: PPMI data release dated **July 1, 2026**. Cohort membership was re-derived directly from
`Participant_Status`, rather than assumed from the prior pipeline's own filtered output:

- `COHORT == 1` (Parkinson's Disease), restricting the pool to 2,173 of 8,808 total participants.
- `ENROLL_STATUS` restricted to a data-driven set of four categories — **Enrolled**, **Complete**,
  **Withdraw Deceased**, and **Withdrew** — chosen by directly measuring how much real visit data
  each status category actually contains (rather than assuming which categories are analytically
  valid). `Withdraw Deceased` patients are explicitly retained to avoid survivorship bias.
  `Withdrew` patients are a new inclusion versus the old pipeline: empirically, all 303 of them
  have real visit histories, with a **median of 11 visits each** — more than the `Enrolled` group's
  own median of 9 — so excluding them was discarding long, valid follow-up records with no
  data-quality justification.
- This yields **1,629 valid PD patients**, the full analytic cohort for this pipeline.

## 3. Visit-Level Assembly: The "Visit Spine"

A single clinic visit in PPMI is recorded across several separate instrument files (motor exam,
cognitive test, falls survey, etc.), each with its own assessment date, and not every instrument is
completed at every visit. Anchoring the visit list to any one instrument (as the prior pipeline did
with the falls survey) silently drops every visit where that particular form wasn't filled out,
even if the patient was seen and other exams were recorded.

Instead, a visit is defined as any `(PATNO, EVENT_ID)` pair appearing in **any** of the 15
time-varying instrument files, with a **canonical visit date** computed as the median assessment
date across whichever instruments have a date for that visit (robust to the rare single mistyped
date, and to the small day-to-day offsets between same-appointment forms). This "visit spine" is
then left-joined against every clinical instrument, so a visit is retained even when a given
instrument (including the falls survey itself) is missing for it.

**Result:** 17,047 total real visits across the 1,629-patient cohort — an average of **10.46
visits per patient** (median 8) versus the old falls-anchored approach's **3.46** (median 3), a
**~3× increase in usable longitudinal history per patient**, achieved without adding a single
synthetic row.

## 4. Feature Extraction

Static (patient-level) features — demographics, diagnosis-history flags, family history, side of
onset — are extracted once per patient. Time-varying (visit-level) features are merged onto the
visit spine from each instrument: MDS-UPDRS Parts I/III/IV (non-motor experience, motor exam, motor
complications), MoCA (cognition), Neuro-QoL mobility items, SCOPA-derived autonomic symptoms and
orthostatic hypotension, Geriatric Depression Scale, dopaminergic therapy status, vitals, and
BMI (computed from weight at each visit and a carried-forward baseline height — the sole
carry-forward used anywhere in this notebook, since PPMI protocol only measures height once).

A data quirk specific to this release — UPDRS-III recorded twice at some visits, once each in the
`PDSTATE`-labeled ON/OFF medication states — was resolved by preferring the ON-state row when both
exist, consistent with the prior pipeline's own rule, but verified here against the codebook's
definition of `PDSTATE` rather than assumed correct.

## 5. Missing Data Philosophy: Nothing Imputed at Assembly Time

Every blank cell in the assembled dataset is a genuine gap in what PPMI recorded — no
forward-filling, no median/mode substitution, and no target construction happens in this notebook.
This is a deliberate departure from the prior pipeline, which forward-filled several clinical
scores (MoCA, therapy status) before any missingness analysis had been done to justify it. Deferring
every fill decision means each one can be independently reviewed, and means a later exploratory
analysis of *why* data is missing (Section 6) is not contaminated by earlier guesses standing in
for real values.

## 6. Missingness Structure: EDA Before Any Imputation Decision

Before deciding how (or whether) to handle any feature's missingness, a dedicated notebook
(`02_EDA_Missingness_and_Collection_Patterns.ipynb`) characterized *why* each feature is missing,
not just how often:

- Visits were placed in true chronological order using each visit's canonical date (not the
  ordinal `VISIT_NUM` label, which does not reliably track calendar order across protocol
  amendments).
- For each feature, missingness was decomposed by **visit type** (is a test simply not
  administered at certain visit types — *structural* missingness — or does it vary unpredictably
  within a visit type — *random* missingness?) and by **calendar timing** (does collection depend
  on elapsed study time, independent of visit label?).
- Typical real-world recollection intervals were measured directly (e.g., confirming several
  instruments are effectively administered on an annual cadence) rather than assumed from protocol
  documentation alone.
- Patient-level versus visit-level missingness was distinguished — some patients simply never
  receive a given instrument at all, which is a different phenomenon from an instrument being
  skipped at only some of a patient's visits.
- Output: a single per-feature reference table (missingness %, pattern type, typical recollection
  interval, patient- vs. visit-level concentration) that directly informs the imputation-tier
  decisions in Section 7, replacing what would otherwise be an unexamined, one-size-fits-all
  imputation rule.

## 7. Sentinel Codes: Flagged, Not Silently Recoded

PPMI uses specific numeric codes to represent non-numeric clinical states — `101` for "Unable to
Rate" (`Gait`, `Postural_Stability`, `Hoehn_And_Yahr_Stage`) and `2`/`4` for "Unknown"/"Uncertain"
(five diagnosis-history fields, `Postural_hypotension`). Treating these as literal numeric scores
would corrupt any downstream model. A dedicated data-cleaning notebook
(`03_Clean_and_Flag_Sentinels.ipynb`) re-audited every feature against the official PPMI data
dictionary and code list — not just the fields already suspected — and converted each sentinel
occurrence to `NaN`, paired with an explicit new binary flag column (e.g., `Gait_was_unable`) so
the model can still learn from the fact that the value was un-ratable, rather than losing that
information the moment it becomes a missing value. This produced 9 new flag columns; the resulting
file, `Full_Visit_Dataset_V2_flagged.csv`, keeps the same 17,047 rows / 1,629 patients, now with 49
columns.

## 8. Modeling-Ready Data Preparation

With the full-visit, sentinel-flagged dataset finalized, four notebooks under
`04_Modeling_Data_Prep/` build the artifacts every downstream model consumes, sharing one governing
rule: **all preprocessing statistics are fit on the training split only**, and no test-split visit
is touched by any fitting or imputation-statistic step.

- **Patient split & fitted statistics (04a).** A single patient-level split (seed 42, 60/20/20,
  stratified on whether the patient has ≥1 real fall label) — **977/326/326 patients** (10,122 /
  3,605 / 3,320 visits) — plus train-only median/mean/std/mode for every feature, saved once and
  reused by every subsequent notebook so no two models are ever tuned against slightly different
  statistics.
- **Two parallel missingness adapters (04b),** because different model families need missingness
  represented differently: a **raw-`NaN` variant** for tree models that natively route missing
  values (XGBoost, HistGradientBoosting), and an **impute + indicator variant** for models that
  require complete input (Logistic Regression, SVC, Random Forest, Extra Trees, k-NN) — every
  imputed value paired with its own `_was_missing` flag, so the model still sees that a value was
  originally absent even after it's been filled.
- **A sequence adapter (04c)** producing per-patient value / mask / time-since-last-observed tensor
  triplets for every time-varying feature with real missingness, plus a fully-observed block and a
  once-per-patient static block — the input format needed for the recurrent (GRU) models in later
  phases, and for a same-architecture MLP baseline in the meantime.
- **A history-augmented tabular adapter (04d)** adding an explicit, strictly-causal lag/delta
  feature block on top of 04b's two variants — the patient's own most recent prior fall label,
  lagged copies of every time-varying feature, and visit-to-visit/baseline deltas for the four
  clinical macro-indicators most associated with progression (`UPDRS_III_Total`, `MoCA Total
  Score`, `Hoehn_And_Yahr_Stage`, `able_weighted_score`). This tests whether cheap, non-recurrent
  history features can capture most of the benefit a full recurrent model would otherwise need to
  earn.
