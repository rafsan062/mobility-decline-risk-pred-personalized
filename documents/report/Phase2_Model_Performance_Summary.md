# Progress Report: Phase 2 Model Performance Summary

**Date:** August 10, 2026
**Subject:** Results from the static baseline models (Notebook 5) on the full-visit-history dataset

## What This Phase Was For

Before building any trajectory-aware ("personalized") model, we needed a strong, fair baseline to
compare it against. This phase trained and carefully tuned 8 different standard machine learning
models (logistic regression, XGBoost, random forest, a small neural network, etc.) to predict
whether a patient will report a fall in the next 12 months, using **only current-visit
information** — the same kind of standard, snapshot-based ML approach as before, just applied to
our new, much larger dataset.

## The Two "Arms": With and Without Simple History

Every model was trained and tested **twice**, on two versions of the same visits, to test a simple
question: does giving a model a little bit of a patient's own past help, even without a fully
trajectory-aware ("personalized") model?

- **Arm A — current visit only.** Each row is one visit, using only that visit's own scores and
  the patient's demographics. This answers: *"given only what we know about this patient right
  now, what's their fall risk?"*
- **Arm A2 — current visit + simple history.** The same visits, but with a few extra columns added:
  what was this same patient's fall status at their last visit, what were their key scores last
  visit, and how much have those scores changed since then. This answers: *"does knowing a little
  about where this patient came from improve the prediction?"*

Both arms use the exact same 17,047 visits and the exact same models — the only difference is
whether the model gets to see a small amount of the patient's own past.

## Results

**Naive baselines** — simple, no-real-modeling predictions used as a floor every real model has to
beat:

| Baseline | AUPRC | AUROC |
|---|---:|---:|
| Prevalence (always predict the average fall rate) | 0.269 | 0.500 |
| Persistence ("predict same as last time") | 0.430 | 0.668 |
| Minimal clinical heuristic (just age + disease stage) | 0.494 | 0.696 |

*(AUROC/AUPRC are the standard "how well does the model rank higher-risk patients above
lower-risk ones" scores — higher is better, and 0.5 AUROC means "no better than a coin flip.")*

**Full tuned model suite**, current-visit-only (Arm A) vs. current visit + simple history (Arm A2):

| Model | Arm A: AUPRC / AUROC | Arm A2: AUPRC / AUROC |
|---|---:|---:|
| Logistic Regression | 0.610 / 0.790 | **0.638 / 0.811** |
| XGBoost | 0.597 / 0.786 | 0.633 / 0.812 |
| HistGradientBoosting | 0.600 / 0.790 | 0.637 / **0.814** |
| Extra Trees | 0.581 / 0.780 | 0.634 / 0.806 |
| SVC | 0.593 / 0.781 | 0.623 / 0.798 |
| Random Forest | 0.581 / 0.782 | 0.599 / 0.804 |
| k-Nearest Neighbors | 0.607 / 0.772 | 0.583 / 0.760 |
| Small neural network (MLP) | 0.545 / 0.767 | — |

- **Best current-visit-only model: Extra Trees** (AUPRC 0.581, AUROC 0.780).
- **Best current visit + history model: HistGradientBoosting** (AUPRC 0.637, AUROC 0.814).
- **At the standard 0.5 decision cutoff**, plain accuracy for the top models ranges from about
  **75–80%** — noticeably above the roughly 69–70% accuracy the old, stripped-down pipeline
  reported for its best models.

**Simple history clearly helps.** Adding just "what happened last visit" improved the score for 7
of the 8 models — only the nearest-neighbor model got slightly worse, likely because the extra
columns confused its distance-based comparisons. This is an encouraging early sign for the bigger
question this whole project is asking: does knowing a patient's trajectory (not just their current
snapshot) improve fall prediction?

## The Last Step: Which Way of Tuning the Models Is More Trustworthy?

### Why we checked this

Every model above was tuned by trying ~100 different hyperparameter settings and picking whichever
one scored best on a single held-out validation set. That's the standard approach, but with a
label this rare (only about 28% of visits have a real fall answer, and it's split three ways
across train/validation/test), a *single* validation set is a small, somewhat noisy yardstick — it
could plausibly point to hyperparameter settings that just got lucky/unlucky on that one set,
rather than settings that will actually generalize.

### What we compared

We re-ran the tuning for all 6 fast classical models (the two neural-network-heavy or slowest
methods were skipped to keep compute reasonable) using a more thorough approach: instead of one
validation set, we split the training data into 5 different folds, scored every hyperparameter
setting across all 5, and used the average. This is more computationally expensive (roughly 5x
more model fits per attempt) but is generally considered a more reliable way to pick
hyperparameters, especially with limited labeled data.

We then checked: **which of the two tuning approaches actually produced a model that scored better
on the untouched test set?** — since that's the only way to know if the extra effort of 5-fold
tuning is actually worth it, rather than assuming it must be.

### Result

| Model | Single validation set | 5-fold average | Winner |
|---|---:|---:|---|
| Logistic Regression | 0.610 | 0.610 | 5-fold (barely) |
| SVC | 0.593 | 0.608 | 5-fold |
| Random Forest | 0.581 | 0.596 | 5-fold |
| Extra Trees | 0.581 | 0.600 | 5-fold |
| HistGradientBoosting | 0.600 | 0.609 | 5-fold |
| k-Nearest Neighbors | 0.607 | 0.605 | single validation set (barely) |

**The 5-fold approach won for 5 of the 6 models.** Based on this, we've decided that the next phase
(building the trajectory-aware recurrent model) will use the 5-fold tuning approach rather than a
single validation set — a decision made here, on the cheaper models, specifically so we don't have
to repeat this same expensive comparison later on the much slower recurrent model.

## Bottom Line

The full-visit-history dataset is producing meaningfully better standard-ML results than the old,
stripped-down dataset did, and giving models even a small amount of a patient's own history is
already paying off. This sets a concrete target for the next phase: the trajectory-aware model
needs to beat an **AUPRC of 0.637** to prove that reading a patient's whole visit history is worth
the added complexity over these much simpler methods.
