# Progress Report: Full-Visit-History Pipeline Rebuild + Baseline Model Results

**Date:** August 6, 2026
**Subject:** Rebuilding the dataset to keep every recorded visit, and first model results

## Summary of Recent Work

Our earlier pipeline only kept a patient's visit if the falls questionnaire was filled out at that
visit, plus a rule requiring at least 2 visits per patient and dropping visits with too much missing
data. That left us with a clean but very small dataset — about 2,566 visits across 927 patients,
roughly 3 visits per patient on average. Since most patients are actually seen far more often than
that, we suspected we were throwing away most of each patient's real history before we ever got to
modeling.

This period was spent rebuilding the dataset **from scratch**, keeping every real, recorded PPMI
visit and treating every gap in the data as real information rather than something to guess-fill,
and then running a full first round of baseline models on it to check whether keeping all this data
actually helps.

### 1. New Dataset: Every Real Visit Kept

We re-derived our patient cohort directly from PPMI's participant status file (1,629 valid PD
patients, including some withdrawn/deceased patients we confirmed have real, valid visit histories)
and defined a "visit" as anything recorded by *any* clinical instrument — not just the falls
survey. This gave us **17,047 visits, averaging about 10 visits per patient (median 8)** — roughly
**3x more history per patient** than before, with zero visits invented or duplicated.

Nothing is imputed or filled in at this stage. If a test wasn't given at a visit, that's recorded
as genuinely missing, exactly as it happened.

### 2. Understanding *Why* Data Is Missing, Before Deciding What To Do About It

Before filling in any missing values, we ran a dedicated analysis of *why* each feature is missing
— is it because a certain visit type simply never includes that test (structural), or is it more
random? This tells us, feature by feature, the right way to eventually handle its gaps, instead of
applying one blanket rule to everything.

We also went back through PPMI's official documentation and found a few values that look like
numbers but actually mean something else — e.g., a score of "101" that really means "clinician was
unable to rate this." We flagged these explicitly (so the model knows "this was unrateable," not
"this scored 101") rather than quietly treating them as numbers or deleting them.

### 3. Preparing the Data for Modeling

We built the pieces every model needs, always fitting anything statistical (like averages used to
fill gaps) only on the training patients, never peeking at the patients held out for testing:

- A single, fixed train/validation/test split of patients (used by every model, so results are
  directly comparable).
- Two versions of the dataset — one left with real gaps for tree-based models that can handle
  missing values natively, and one with gaps filled in plus a flag marking "this was filled in," for
  models that need complete data.
- A version that adds a simple form of history: for each visit, "what did this same patient's key
  scores look like last time, and how much did they change?"

### 4. First Model Results

We then trained and carefully tuned eight different models (including logistic regression, XGBoost,
random forest, and a small neural network), each one twice — once using only the current visit's
information, and once also given that simple visit-to-visit history — to see how well we can
predict whether a patient will report a fall in the next year.

**Headline numbers** (AUROC and AUPRC — the standard ways to measure how well a model ranks
higher-risk patients above lower-risk ones; higher is better, 0.5 AUROC is "no better than random"):

| | Old pipeline (stripped dataset) | New pipeline (full visit history) |
|---|---|---|
| Visits used | 2,566 | 17,047 |
| Best AUROC | ~0.75 | **0.81** |
| Best AUPRC | ~0.54 | **0.63** |

**The new approach is outperforming the old one on the metrics that matter most for this kind of
prediction task** — and it's doing so on a feature set that's still missing a few clinically
relevant items (mobility/freezing measures) the old pipeline's best result had access to. This is a
strong early signal that keeping the full visit history, instead of stripping the dataset down, was
the right call.

We also confirmed that giving a model simple "what happened last visit" history clearly helps —
nearly every model improved when we added it, which is an encouraging sign for our bigger question
of whether tracking a patient's evolving trajectory (not just a snapshot) improves fall prediction.

## Next Steps

- Build the first true trajectory-aware model (a recurrent neural network that reads a patient's
  full visit history in order) and see if it beats the simple "last visit" history features above.
- Revisit adding the missing mobility/freezing features once we've confirmed the trajectory model is
  worth the added complexity.
- Add statistical confidence intervals to these results so we can say with confidence, not just a
  point estimate, that the new approach is better.
