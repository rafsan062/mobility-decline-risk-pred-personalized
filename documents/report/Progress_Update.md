# Progress Report: Pipeline Refactor and Data Migration

**Date:** July 1, 2026
**Subject:** Update on PD Mobility Decline Dataset Pipeline

## Summary of Recent Work
We have successfully refactored the initial longitudinal data pipeline to utilize the most up-to-date PPMI data release (July 1, 2026). The primary focus of this update was to establish a rigorous, academically sound foundation for our dataset by eliminating potential sources of data leakage and creating robust documentation.


### 1. Data Source Migration
The pipeline now seamlessly points directly to the latest `01Jul2026` dataset downloads. The inclusion criteria has been strictly parameterized to isolate valid Parkinson's Disease subjects (`COHORT == 1`) who are 'Enrolled', 'Complete', or 'Withdraw Deceased'. The latter group was explicitly retained to ensure the dataset captures the clinical trajectories of those who passed away, eliminating survivorship bias. This yields 773 final patients with valid longitudinal targets.

### 2. Implementation of Canonical Date Alignment
Previously, the pipeline anchored all longitudinal visits to the date of the UPDRS Part III motor exam. We have upgraded this to a mathematically robust **Canonical Date Strategy**. The code now collects the timestamp of every single assessment taken during a specific visit (e.g., Vitals, MoCA, UPDRS I, etc.), calculates the median date, and rounds to the nearest day. This resolves multi-day visit offsets natively and prevents temporal misalignment.

### 3. Strict Removal of Imputation (Leakage Prevention)
To ensure our future predictive models are completely immune to future-data leakage, we have stripped out all forward-filling (`ffill`) and time-based imputation (`merge_asof`) for clinical scores (like MoCA and Therapy Status). If a patient did not take a specific test at a specific visit, the dataset now accurately reflects this as missing (`NaN`). 
*Note: We maintained the carry-forward logic solely for patient Height so we could continue to calculate BMI longitudinally.*

### 4. Baseline Dataset Finalized (No Deltas)
We have removed all calculated `_delta` features (e.g., changes in UPDRS scores) from the base dataset. These will be engineered at the modeling stage *after* we finalize our imputation strategy, ensuring we don't accidentally leak information across time steps.

### 5. Feature Dictionary Generated
We generated a comprehensive `Feature_Dictionary.xlsx` file in the `Pipeline/data/` folder. This Excel file automatically maps all 41 of our finalized features against the official PPMI Data Dictionary, providing the official plain-English description and categorical code mappings for every variable.

## Next Steps
The foundational dataset (`Longitudinal_Final_Data_V3.csv`) is now clean, robust, and mathematically sound. The next step will be to explore missingness patterns, decide on an appropriate imputation strategy for the predictive model, and engineer the temporal delta features.

### 6. Target Binarization for Classification
The prospective target feature (`FLNFR12M_next`) has been officially configured for binary classification. Patients are now classified as `1.0` if they report any falls in the subsequent 12-month follow-up window, and `0.0` if they report no falls. This simplifies the predictive task and aligns the dataset perfectly for binary machine learning models.

### 7. Imputation Strategy
To stabilize our Neural Mixed-Effects (NME) and Gated Recurrent Unit (GRU) models against missing data while strictly preventing the curse of dimensionality and overfitting, we executed a hybrid, three-tiered imputation strategy in `02_NaN_Analysis.ipynb`. 

The explicit feature-by-feature processing logic is detailed below:

| Feature Category / Specific Features | Missingness Flag Added? | Imputation Strategy | Rationale |
| :--- | :---: | :--- | :--- |
| **Tier 1: High Missingness (Structural Zeros)**<br>• `Dopaminergic therapy started`<br>• `MDS-UPDRS PartIV score` | **Yes**<br>(`_isna`) | **Structural Zero (`0.0`)** | Missing values explicitly indicate the clinical absence of therapy or motor complications. |
| **Tier 1: High Missingness (Cognition)**<br>• `MoCA Total Score` (????) | **Yes**<br>(`_isna`) | **Forward-Fill &rarr; Median Fallback** | Captures true cognitive trajectory. Zeros were prohibited to prevent simulating extreme dementia. |
| **PPMI Sentinel Codes**<br>• `Gait`<br>• `Postural_Stability`<br>• `Hoehn_And_Yahr_Stage` | **Yes**<br>(`_unable` if `101.0`) | **Extract Sentinel &rarr; Forward-Fill &rarr; Median** | Prevents models from treating "Unable to Assess" (`101.0`) as a hyper-severe continuous state. |
| **Tier 2: Low Missingness (Clinical & Vitals)**<br>• `UPDRS_III_Total`, `BMI`, `Total Depression Score`<br>• All Neuro-QoL items<br>• Autonomic symptoms & UPDRS I | **No** | **Forward-Fill &rarr; Median/Mode Fallback** | Patient history is the most accurate predictor. Flags explicitly omitted to restrict input dimensionality. |
| **Tier 3: Static Demographics**<br>• `SEX`, `RACE`, `FamilyHistory`<br>• Baseline diagnostic symptoms | **No** | **Cohort Mode** | Rare residual missingness in static demographics safely defaults to the most frequent clinical presentation. |
| **Target Safety (Leakage Prevention)**<br>• `Falls in next 12 months`<br>• `Months_to_next_visit`, `TOTAL_VISITS` | **No** | **Strictly Excluded** | Absolutely no imputation allowed on prospective targets or future-looking metadata. |
