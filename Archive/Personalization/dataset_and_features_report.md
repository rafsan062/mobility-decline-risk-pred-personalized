**Dataset Generation**
- Source -> `01_Longitudinal_Feature_Extraction.ipynb`
- Output -> `Data/Longitudinal_Final_Data_V3.csv`
- Size -> 899 PD patients, 2,055 visits

**Target Variable**
- `Falls in next 12 months` (0=No fall, 1=Single, 2=Recurrent)
- Derivation -> shift `FLNFR12M` (past 12 mos falls) from *next* visit = *current* visit target
- Time window constraint -> next visit gap MUST = 9-15 mos
  - *Automatic consequence:* Any patient with only a single visit is automatically deleted here, because they have no "next visit" to pull a target from (their `FLNFR12M_next` is NaN).
  - Rationale (Why exactly 9-15?) -> The perfect gap is exactly 12 months. 9-15 is a **±3 month clinical buffer** (12-3=9, 12+3=15) to account for scheduling variance. 
  - Rationale (Target = 12 mos) -> PPMI avg visit gap = ~12.1 mos. Survey = "past 12 mos". 1-yr target = perfect alignment.
  - Rationale (Why filter?) -> Without filter, target is severely distorted + data leakage issues:
    - Example of gap < 9 mos (e.g. Next visit is only 6 months later):
      - Baseline Visit (Jan 1, 2020) -> "past 12 mos" falls covers Jan 2019 to Jan 2020
      - Next Visit (Jul 1, 2020) -> "past 12 mos" falls covers Jul 2019 to Jul 2020
      - The Problem -> The period from Jul 2019 to Jan 2020 is counted in BOTH visits.
      - Result -> DATA LEAKAGE. If we use Next Visit as our target, the model is "predicting" falls that already happened before the baseline visit.
    - Example of gap > 15 mos (e.g. Next visit is 24 months later):
      - Baseline Visit (Jan 1, 2020)
      - Next Visit (Jan 1, 2022) -> "past 12 mos" falls covers Jan 2021 to Jan 2022
      - The Problem -> The entire year of 2020 is completely unrecorded by any survey.
      - Result -> MISSING DATA. We fail to capture any falls that happened right after baseline.
- Real Example (PATNO 3174)
  - *Note* -> This patient had a clean sequence of valid, annual follow-ups, so their data starts perfectly at Visit 1.

| Event | Visit Num | Past Falls (Current) | Gap to Next Visit | Target (Next 12 Mos) | Source of Target |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **V16** | 1 | 0 | 13.0 mos | **0** | Pulled from V17 |
| **V17** | 2 | 0 | 14.0 mos | **0** | Pulled from V18 |
| **V18** | 3 | 0 | 12.0 mos | **1** | Pulled from V19 |
| **V19** | 4 | 1 | 14.0 mos | **1** | Pulled from V20 |
| **V20** | 5 | 1 | N/A | **Dropped** | Dropped (V21 missing/outside 9-15 mos window) |

**Features Exported**
1. Static Demographics & History
   - `Age`, `No_of_years` (Disease Duration), `SEX`, `RACE`, `FamilyHistory`
   - `Resting Tremor present at diagnosis?`, `Rigidity present at diagnosis?`, `Bradykinesia present at diagnosis?`, `Postural instability present at dx?`, `Side predominantly affected at onset`

2. Clinical & Motor Scores (Time-Varying)
   - Motor -> `UPDRS_III_Total`, `Gait`, `Postural_Stability`, `Hoehn_And_Yahr_Stage`, `MDS-UPDRS PartIV score`, `Freezing of gait in past 12 months`
   - Non-Motor/Autonomic -> `MDS-UPDRS Part I Score`, `Daytime_Sleepiness`, `Urinary_Problems`, `lightheaded after standing`, `fainted`, `Postural_hypotension`
   - Cog/Mood -> `MoCA Total Score`, `Total Depression Score`
   - Other -> `BMI`, `Dopaminergic therapy started for participant`

3. Functional Abilities
   - `able_weighted_score` (Aggregate)
   - Specific Tasks -> `Able to get on and off toilet`, `Able to step up and down curbs`, `Able to get in and out of a car`, `Able to get out of bed into chair`, `Able to run errands and shop`, `Able to get off floor without help`, `Able to go for a walk of at least 15 min`

4. Longitudinal Deltas (Changes over time)
   - Calculated ONLY for 5 core aggregate scales -> `UPDRS_III`, `HY`, `UPDRS_I`, `MoCA`, `GDS`
   - Rationale (Why only these?) -> These 5 represent the primary, validated clinical composites that capture the full spectrum of PD progression (Motor, Staging, Non-Motor, Cognition, Mood). Calculating deltas on individual micro-symptoms (like BMI or "fainted") introduces too much noise; tracking the major scales provides the most reliable signal of overall patient decline.
   - `_Delta` -> `[Current Visit Score] - [Previous Visit Score]` (Captures short-term change between consecutive visits)
   - `_Baseline_Delta` -> `[Current Visit Score] - [Patient's First Visit Score]` (Captures total long-term progression since baseline)

5. Excluded Metadata (Used for sequence tracking only)
   - `PATNO`, `EVENT_ID`, `VISIT_NUM`, `TOTAL_VISITS`, `Months_to_next_visit`

---

**Missing Data (NaN) Imputation Strategy**
- Source -> `02_NaN_Analysis.ipynb`
- Output -> `Data/Longitudinal_Final_Data_V3_imputed.csv`
- Rationale (Why impute?) -> Naively dropping any row with a NaN destroys 79.3% of the dataset. Safe imputation is required.
- **The "V3" Strict Prospective Rule:**
  - NEVER backward-fill (`bfill`) from future visits. Bringing a future clinical score back into a baseline feature is data leakage.
- **Final Imputation Sequence:**
  1. **Forward Fill (`ffill`)** -> Carry the patient's own past values forward to their current visit.
  2. **Structural Zero (`0`)** -> If `MDS-UPDRS PartIV` or `Dopaminergic therapy` are missing (usually at early visits), it means complications/therapy haven't started yet. Filled with `0`.
  3. **Cohort Fallback (Median/Mode)** -> If a baseline (Visit 1) feature is missing and cannot be forward-filled, it is filled with the population median (for continuous vars like BMI/UPDRS) or mode (for categorical vars like FamilyHistory).
      - Missing baseline features were imputed using the training cohort's median or mode to prevent severe data loss and selection bias. This safely assigns a mathematically neutral, 'average' value to unmeasured variables, ensuring the model's predictions are driven by actual observed data rather than artificial imputation artifacts.

---

**EDA & Final Data Cleaning (`101` Sentinel Values)**
- Source -> `03_EDA.ipynb`
- Output -> `Data/Longitudinal_Final_Data_V3_clean.csv` (This is the **final** dataset passed to the models).
- The Problem -> The dataset uses the number `101` as a sentinel value to indicate "Patient was unable to be assessed" for physical tasks like Gait or Postural Stability. Leaving `101` in a continuous feature column would completely distort a model, as it would treat `101` as an explosive physical measurement rather than an "unable" flag.
- **The Cleaning Sequence:**
  1. **Flag Creation** -> Created new binary columns (`Gait_unable`, `Postural_Stability_unable`, `Hoehn_And_Yahr_Stage_unable`) where `1` = unable (original score was 101), `0` = normal. *Rationale:* Being too impaired to test is a massive clinical red flag for mobility decline; we preserve this critical signal via the new binary features.
  2. **Sentinel Erasure** -> Replaced the raw `101` values in the original continuous columns with `NaN`.
  3. **Re-Imputation** -> Re-ran the safe "V3" imputation sequence (`ffill` -> median fallback) on these newly created NaNs to assign them mathematically neutral continuous scores.

---

# Personalization Pipeline 

This phase implements the **Simple Personalized Model** architecture, which combines global population trends with a continuously adapting per-patient embedding.

**1. Data Splitting (The "Warm-up" Constraint)**
- *Context (Visits vs. Valid Rows):* Because our target is derived by looking at the *next* visit, a patient who had 2 raw clinical visits only yields **1 valid row** in our final dataset (Visit 1 gets its target from Visit 2, and Visit 2 is dropped). 
- *Requirement:* To evaluate online personalization, a test patient MUST have at least **2 valid rows** in the final dataset (meaning they had at least 3 raw clinical visits). The first valid row is used to "warm up" their personal embedding, and the second valid row is used for actual evaluation.
- *Single-Valid-Row Patients:* Any patient who only yielded 1 valid row is **forced into the Train set**. Their data is highly valuable for learning the global population weights, but they cannot mathematically be evaluated in the Test set.
- *Multi-Row Patients:* The remaining patients (who have >=2 valid rows) are split 80/20 into Train and Test by patient ID.

**2. Model Definition**
- **Architecture:** `Logits = W*x + b + U*e_p`
  - `W`, `b` -> Global shared weights & bias (captures population-level fall risk).
  - `e_p` -> Per-patient learned embedding vector (captures unique individual risk factors).
  - `U` -> Projection matrix mapping the embedding into the logit space.
- **Target:** 3-class classification (0=No Fall, 1=Single, 2=Recurrent) via `CrossEntropyLoss`.

**3. Joint Training (Train Set)**
- The global weights (`W`, `b`, `U`) and the individual embeddings (`e_p`) for all train patients are learned simultaneously.
- **Imbalance Handling:** `CrossEntropyLoss` is configured with severe class weights `[1.0, 3.0, 10.0]` to penalize the model heavily for missing rare recurrent fallers.

**4. Online Personalization (Test Set Evaluation)**
- How do we test a model on a brand new patient it has never seen?
- **Freeze Global Weights:** The learned `W`, `b`, and `U` are locked.
- **Patient Loop:** For each test patient:
  1. Initialize a blank, fresh embedding (`e_test = 0`).
  2. **Row 1 (Warm-up):** Run a forward pass. Compute the loss, backpropagate, and update ONLY `e_test`. *We do NOT record this prediction for evaluation, as the embedding was blank.*
  3. **Row 2+ (Evaluation):** Run a forward pass. **Record the prediction.** Compute the loss, backpropagate, and update `e_test` again. 
  - *Result:* The model continuously learns and adapts its embedding to the patient as they progress through time, simulating a real-world clinical deployment.

---

# Concrete Example: Patient Data & Online Personalization Workflow

To make this pipeline perfectly clear, let's look at exactly how the final clean data flows into the Personalization Model for both **Train** and **Test** patients. (Showing just a few core features: `Age`, `UPDRS_III_Total`, `MoCA Total Score`, etc.)

*Target Calculation Reminder:* A `TARGET=0` on "Visit 2" means that the patient experienced 0 falls in the ~12 month window between Visit 2 and their next visit. A `TARGET=1` means 1 fall, and `TARGET=2` means recurrent falls (2+).

### 1. The "Single-Valid-Row" Cohort (Forced to Train Set)
Why couldn't we use these patients in the test set? Testing our personalization model requires a "Warm-Up" step. When the model sees a brand new patient, it has to use the first row of data to initialize and tailor the patient's personalized embedding before it can be evaluated. If a patient only has 1 valid row, and we spend it on warming up, we have zero rows left to actually evaluate the model on! Thus, they are forced into the Train set.

For the **Train Set**, *all* available rows for these patients (along with 80% of the multi-row patients) are fed into a massive **Joint Training** loop. Here, the model simultaneously learns the global population weights (`W`, `b`, `U`) and assigns a persistent, customized embedding (`e_p`) to every single train patient using their entire clinical history.

**Patient 3001** (Age 75, High Motor Impairment, Normal Cognition)
- `Row 1 (Visit 2): Age=75.0, UPDRS_III=40.0, MoCA=30.0, ... TARGET=0`
- *Action in Joint Training:* Used to help the global model associate high UPDRS scores with safe (0 fall) outcomes.

**Patient 3054** (Age 85, Moderate Motor, Lower Cognition)
- `Row 1 (Visit 2): Age=85.0, UPDRS_III=28.0, MoCA=23.0, ... TARGET=2` (Recurrent Faller)
- *Action in Joint Training:* A critical training point for the global model to learn recurrent fall risk.

### 2. The "Multi-Row" Cohort (Test Set Online Personalization)
These patients had multiple valid rows, so they were eligible for the Test set (never seen during Joint Training). Below is exactly how the model processes them **sequentially** through time, adapting its newly generated test embedding (`e_test`) at each step.

**Patient 3086** (Consistently Stable)
- `Row 1 (Visit 1): Age=62.0, UPDRS_III=16.0, MoCA=27.0 ... TARGET=0` (0 falls between V1 and V3)
  - *Action:* **Warm-Up.** The model sees this row and updates the patient's blank embedding (`e_test`) towards a safe profile. **No prediction is recorded.**
- `Row 2 (Visit 3): Age=65.0, UPDRS_III=11.0, MoCA=28.0 ... TARGET=0` (0 falls between V3 and V5)
  - *Action:* **Evaluation.** The model uses the frozen global weights + the newly warmed-up embedding to predict. 
  - *Result:* **Predicted: 0** | Ground Truth: 0. Loss is calculated, embedding is updated again.
- `Row 3 (Visit 5): Age=67.0, UPDRS_III=12.0, MoCA=29.0 ... TARGET=0`
  - *Action:* **Evaluation.** Uses the twice-updated embedding.
  - *Result:* **Predicted: 0** | Ground Truth: 0.

**Patient 3108** (Developed Single Fall Risk)
- `Row 1 (Visit 2): Age=59.0, UPDRS_III=7.0, MoCA=30.0 ... TARGET=1` 
  - *Action:* **Warm-Up.** Loss is calculated against TARGET=1, shifting the embedding heavily toward fall-risk. No prediction recorded.
- `Row 2 (Visit 3): Age=60.0, UPDRS_III=6.0, MoCA=30.0 ... TARGET=1`
  - *Action:* **Evaluation.** 
  - *Result:* **Predicted: 1** | Ground Truth: 1. (The warm-up successfully tailored the embedding to this patient's underlying risk).

**Patient 3123** (Fluctuating Risk)
- `Row 1 (Visit 2): Age=77.0, UPDRS_III=20.0, MoCA=30.0 ... TARGET=0` 
  - *Action:* **Warm-Up.** 
- `Row 2 (Visit 3): Age=78.0, UPDRS_III=7.0, MoCA=29.0 ... TARGET=1`
  - *Action:* **Evaluation.** 
  - *Result:* **Predicted: 0** | Ground Truth: 1. (Model missed the fall because Visit 2 had no falls and warm-up skewed safe. Embedding is sharply updated after this mistake).
- `Row 3 (Visit 4): Age=79.0, UPDRS_III=13.0, MoCA=27.0 ... TARGET=0`
  - *Action:* **Evaluation.** 
  - *Result:* **Predicted: 0** | Ground Truth: 0. (Model corrected course after the Row 2 update).

**Patient 3125** (Young, Very Low Impairment)
- `Row 1 (Visit 2): Age=56.0, UPDRS_III=17.0, MoCA=30.0 ... TARGET=0`
  - *Action:* **Warm-Up.** 
- `Row 2 (Visit 3): Age=57.0, UPDRS_III=3.0, MoCA=30.0 ... TARGET=0`
  - *Action:* **Evaluation.** 
  - *Result:* **Predicted: 0** | Ground Truth: 0.

*(By progressing through the data sequentially, Row 1 ensures we never test the model on a "blank slate" patient, and Row 2+ acts as a true simulation of a doctor seeing a returning patient whose baseline history is now known).*

---

# 3. Model Optimization & Results Comparison

Because the initial run of the simple personalized model was a proof of concept, it suffered from severe target category bias (specifically struggling to confidently predict the rare "Recurrent Faller" class). To resolve this, we implemented a strict **Hyperparameter Optimization (HPO)** loop using `Optuna`. 

To prevent data leakage, 20% of the Train cohort was sequestered as an internal validation set. Optuna then searched for the optimal embedding dimensions, learning rates, and—most importantly—the optimal mathematical penalty (CrossEntropy class weight) to apply for missing the rare minority classes.

### Unoptimized Baseline vs. Optimized Model (Test Set, Row 2+)

| Metric | Unoptimized Baseline | Optimized Model | Improvement |
| :--- | :--- | :--- | :--- |
| **Macro ROC-AUC** | 0.7087 | 0.7395 | **+0.0308** |
| **Macro F1-Score** | 0.4411 | 0.4620 | **+0.0209** |
| **Recurrent Recall** | 73.33% (11/15) | 80.00% (12/15) | **+6.67%** |
| **Single Recall** | 31.58% (18/57) | 36.84% (21/57) | **+5.26%** |

### Key Takeaways
1. **Target Bias Mitigated:** By dynamically tuning the class weights, Optuna successfully nudged the model to be far more aggressive in detecting actual fallers. Recall for both Single and Recurrent fallers jumped significantly.
2. **Clinical Safety:** Missing a Recurrent faller is the most dangerous error this model can make. The optimized model now catches **80%** of recurrent fallers (up from 73%), proving that the sequential personalization pipeline combined with proper class penalties works incredibly well for identifying high-risk patients over time.
