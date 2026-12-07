# Improvement Notes (Longitudinal Pipeline)

## Current V2 Goal
- Keep `Longitudinal_Feature_Extraction_V2.ipynb` as close as possible to the original `Model_Development.ipynb` feature set.
- Preserve longitudinal structure (`1 row per patient per visit`) while avoiding major feature expansion for now.

## Confirmed Design Choices
- **Spine:** Keep UPDRS Part III visits as timeline anchor (`PATNO`, `EVENT_ID`, `INFODT`).
- **Target source:** Keep target labels from `Determination_of_Freezing_and_Falls_22Oct2025.csv` (`FLNFR12M`, `FRZGT12M`), merged onto visit spine.
- **Missingness:** Keep NaN for non-measured visit features; avoid blanket zero-fill.
- **Cohort validity:** Keep patients with >= 2 visits for longitudinal modeling.
- **Temporal Alignment (Next Visit Prediction):** The target has been shifted so that features from the current visit predict the fall status of the **next visit** (transforming the model into a true prospective risk predictor).
- **Longitudinal Dynamics (Deltas):** Added "Delta" features (change from previous visit and change from baseline) for core motor and clinical scores to capture the velocity of decline.
- **Composite Score Preference:** Kept the `able_weighted_score` as the primary functional feature while dropping the 7 raw Neuro-QoL items to maintain consistency with the original baseline and reduce dimensionality.

## Reversions to Stay Close to `Model_Development.ipynb`
- Reverted race handling back to `RACE_clean` via `infer_race(...)` (instead of expanded raw `RA*` one-hot columns).
- Reverted family history back to original behavior:
  - `ANYFAMPD` is aggregated directly with patient-level `max()`,
  - no fallback derivation from component columns in baseline V2.
- Kept advanced alternatives documented as future experiments, not part of baseline extraction.

## High-Value Improvement Candidates (Next Iteration)
- **UPDRS Part III specific motor/context signals:** `PDTRTMNT`, `PDSTATE`, `NP3FRZGT`, `NP3RISNG`, `NP3POSTR`, `NP3BRADY`
- **Part I granularity:** consider `NP1LTHD`, and/or compare `NP1RTOT` vs `NP1PTOT`.
- **Part IV granularity:** consider `NP4OFF`, `NP4DYSKI` in addition to `NP4TOT`.
- **Falls file context:** consider `PTCGBOTH` (report source) as target reliability signal.
- **Family history robustness (future option):** add `ANYFAMPD` fallback from component fields (`BIOMOMPD`, `BIODADPD`, `FULSIBPD`, `HAFSIBPD`, `MAGPARPD`, `PAGPARPD`, `MATAUPD`, `PATAUPD`, `KIDSPD`) only after baseline comparison.

## Leakage / Redundancy Guardrails
- Do not use post-fall consequence fields (`INJ*`, `FLL*`) to predict whether a fall occurs at the same timepoint.
- Watch overlap:
  - `NHY` vs `NP3PSTBL` (strong structural overlap),
  - `NP1RTOT` with MoCA/GDS (possible double counting of cognition/mood domains).

## Results & Model Refinement
- **Overfitting Resolution:** Implemented Random Forest regularization (`max_depth`, `min_samples_leaf`) which narrowed the gap between training and test performance.
- **Benchmarking:** Current models (ExtraTrees, Tuned RF) achieve an ROC-AUC of **0.78** on the future severity task, significantly outperforming the simple "carry-forward" heuristic (0.66).
- **Two-Stage Roadmap:** Identified a two-stage pipeline (Binary Risk -> Severity Classifier) as the most promising architectural improvement.

## Strategic Questions for Next Phase
- **Feature Expansion vs. Personalization:** Given that we are hitting a performance ceiling (~0.56 Macro F1), should we prioritize extracting more granular features from the raw CSVs (motor sub-scores, autonomic symptoms) or move directly to the personalization architecture?
- **Workflow Divergence:** Since our current longitudinal feature set differs significantly from the original Model_Development.ipynb and the personalization.pdf plan, we must decide if it's worth validating new features on our current pipeline before committing to a complex personalization implementation.
