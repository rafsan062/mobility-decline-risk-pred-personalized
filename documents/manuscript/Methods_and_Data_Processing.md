# Methods: Data Acquisition and Preprocessing

## 1. Study Population and Dataset
The data utilized in this study were obtained from the Parkinson’s Progression Markers Initiative (PPMI) database (www.ppmi-info.org/data). For the current analysis, the dataset downloaded as of July 1, 2026, was utilized. The initial cohort was defined using the participant status records, restricting inclusion strictly to participants definitively diagnosed with Parkinson's Disease (Cohort = 1). To ensure longitudinal data quality and robust follow-up, the study population was further refined to include only individuals whose enrollment status was designated as either "Enrolled", "Complete", or "Withdraw Deceased". Patients designated as "Withdraw Deceased" were explicitly retained to prevent survivorship bias, ensuring the model accounts for clinical trajectories leading up to mortality. 

## 2. Feature Extraction and Selection
A comprehensive set of demographic, clinical, cognitive, and autonomic features was extracted to characterize disease progression. Key baseline features included age at visit, biological sex, race, disease duration, and phenotypic presentation at diagnosis (e.g., presence of resting tremor, rigidity, bradykinesia). 

Longitudinal clinical assessments were incorporated, including:
- **Motor Function:** MDS-UPDRS Part I, III, and IV scores, capturing non-motor experiences of daily living, comprehensive motor evaluation, and motor complications.
- **Cognitive Function:** Montreal Cognitive Assessment (MoCA) total scores.
- **Psychiatric Symptoms:** Geriatric Depression Scale (GDS) short-form total scores.
- **Autonomic Function:** Features indicating autonomic impairment, such as self-reported fainting and lightheadedness upon standing (derived from SCOPA-AUT), and objective postural hypotension records.
- **Therapeutic Intervention:** Initiation of dopaminergic therapy status.
- **Anthropometrics:** Body Mass Index (BMI), calculated from patient weight and baseline height.

## 3. Longitudinal Data Alignment
A core challenge in longitudinal observational studies is the variability in assessment schedules across different clinical instruments. To harmonize the temporal sequence of events without introducing bias, a "Canonical Date" alignment strategy was developed. For a given visit event (e.g., "V01"), the exact assessment dates from all relevant instruments (UPDRS, MoCA, Vitals, etc.) were aggregated. The median date across all assessments for that specific patient and event identifier was calculated and rounded to the nearest day. This median temporal anchor served as the canonical date for the visit, providing a robust timeline for merging diverse clinical data.

## 4. Handling Missing Data and Mitigating Information Leakage
To ensure the integrity of any subsequent predictive modeling, stringent measures were taken to prevent future data leakage. Missing longitudinal values across clinical assessments (such as MoCA scores or dopaminergic therapy status) were left un-imputed (`NaN`) during the dataset construction phase. Forward-filling (last-observation-carried-forward) techniques were explicitly avoided for time-varying clinical scores to ensure that a patient's state at a given visit accurately reflects only the empirical measurements taken at that exact time point. The sole exception to this rule was patient height; because height is standardly measured only at the baseline visit within the PPMI protocol, baseline height was utilized to calculate BMI at subsequent follow-up visits where only weight was recorded. No target leakage features (such as calculated deltas of clinical scores) were included in the foundational dataset; such features are reserved for strict, time-aware feature engineering during the modeling pipeline.

## 5. Target Variable Definition
The primary predictive target for this study is the occurrence of any fall within the subsequent 12-month period (9 to 15-month follow-up window). This variable was constructed prospectively by time-shifting the reported falls from the subsequent visit. For the purpose of binary classification, the target was binarized such that patients reporting one or more falls in the next 12 months were classified as positive (1.0), and patients reporting no falls were classified as negative (0.0).

## 6. Three-Tiered Imputation Strategy (NME & GRU Optimization)
To stabilize the Neural Mixed-Effects (NME) and Gated Recurrent Unit (GRU) models against missing data while strictly preventing the curse of dimensionality and overfitting, a hybrid, three-tiered imputation strategy was applied:

### Tier 1: High Missingness (Therapy, Motor Complications, Cognition)
For features with significant structural missingness, explicit binary indicators were created (`DOPTHERST_isna`, `NP4TOT_isna`, `MCATOT_isna`) to allow models to learn the missingness pattern directly. Missing values in Dopaminergic Therapy (`DOPTHERST`) and MDS-UPDRS Part IV (`NP4TOT`) were imputed with structural zeros (`0.0`) to mathematically represent the clinical absence of therapy or motor complications. For MoCA scores (`MCATOT`), patient-bounded forward-fill (`ffill`) was applied, with any residual baseline missingness falling back to the training-cohort median. Zeros were strictly prohibited for MoCA to avoid simulating extreme cognitive impairment.

### Tier 2: Low Missingness (Clinical & Vitals)
For the remaining time-varying clinical features (e.g., BMI, UPDRS III, GDS, Neuro-QoL, and Vitals), binary missingness indicators were *not* created to restrict the input dimension size and prevent model overfitting. These features were first forward-filled within each patient block. Any residual missingness at baseline was imputed using the training-cohort median (for continuous variables) or mode (for categoricals).

### Tier 3: Static Demographics
Static patient demographic features (e.g., `RACE`, `SEX`) were filled using the training-cohort mode for any rare residual missingness. `Age` and `Disease_Duration` were calculated dynamically during feature extraction to guarantee zero missingness.

### Target Safety
The prospective outcome target, `Falls in next 12 months` (`FLNFR12M_next`), was explicitly excluded from all imputation logic. Any sequence step missing a valid prospective target inside the strict 9-15 month window is natively excluded from model training and evaluation.

## 7. Feature Engineering and Dimensionality Reduction
To optimize the feature space for sequence modeling and avoid the curse of dimensionality, a focused feature engineering protocol was executed on the imputed dataset. 

### Dimensionality Reduction (Active Dropping)
To prevent multicollinearity, redundant sub-features were actively dropped:
- **Neuro-QoL Consolidation**: Seven redundant sub-questions regarding daily mobility were actively dropped in favor of retaining only the `able_weighted_score`.

### Temporal and Baseline Deltas
To capture the velocity of disease progression without exploding the feature space, temporal deltas (change from the immediate previous visit) were computed exclusively for macro-indicators:
- `UPDRS_III_Delta` (Motor decline velocity)
- `MoCA_Delta` (Cognitive decline velocity)
- `HY_Delta` (Disease staging transitions)
- `Mobility_Delta` (Functional mobility velocity)

Additionally, baseline deltas (total change from the patient’s initial enrollment visit) were calculated for `UPDRS_III_Total` and `MoCA Total Score`. All engineered features were merged to create the final, mathematically optimized modeling dataset.

## 8. Sentinel Value Processing (Unable to Assess)
During the feature engineering phase, explicit data-quality checks were performed for standard PPMI sentinel codes, notably the value `101` ("Unable to Assess") found within specific clinical scores (e.g., `Gait`, `Postural_Stability`, `Hoehn_And_Yahr_Stage`). To prevent predictive models from interpreting `101` as a continuous numeric state, these occurrences were transformed into independent binary indicators (e.g., `Gait_unable`). The raw `101` values were then replaced with `NaN` and safely re-imputed using the forward-fill and median fallback strategy established in Tier 2.
