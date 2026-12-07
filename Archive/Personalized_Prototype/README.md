# Simple Personalized Model — Prototype Documentation

## Overview

This document explains the **Simple Personalized Model** for predicting fall risk in Parkinson's Disease (PD) patients.  The model is implemented in [`01_Simple_Personalized_Model.ipynb`](./01_Simple_Personalized_Model.ipynb).

The key idea: instead of one global model for everyone, we learn a small **per-patient adjustment** so the model can adapt to each individual's disease trajectory.

---

## 1. What Does the Dataset Look Like?

The dataset (`Longitudinal_Final_Data_V3_imputed.csv`) contains **2,055 rows** from **899 PD patients**.

**Each row = one clinical visit for one patient.**

A patient with 4 clinic visits will have 4 rows. Here's a simplified example:

| PATNO | VISIT_NUM | Age | Gait | MoCA Score | Falls in past 12 mo | **Falls in next 12 mo** |
|-------|-----------|-----|------|------------|---------------------|------------------------|
| 3001  | 2         | 75  | 1.0  | 30         | 1                   | **0**                  |
| 3003  | 2         | 67  | 1.0  | 25         | 0                   | **1**                  |
| 3003  | 3         | 68  | 2.0  | 28         | 1                   | **0**                  |
| 3003  | 4         | 69  | 2.0  | 27         | 0                   | **0**                  |

Key columns:
- **PATNO** — unique patient ID
- **VISIT_NUM** — which visit this is (chronologically ordered)
- **Features** — clinical measurements taken at each visit
- **Falls in next 12 months** — the **target** we're predicting (see below)

**Note:** Patient 3001 has 1 row (single-visit patient). Patient 3003 has 3 rows (multi-visit patient). This distinction matters for how we split the data.

---

## 2. What Are We Predicting?

The target variable is **"Falls in next 12 months"** — a **3-class** categorical variable:

| Value | Meaning           | Count in dataset |
|-------|-------------------|------------------|
| **0** | No fall           | 1,432 (69.7%)    |
| **1** | Single fall       | 482 (23.5%)      |
| **2** | Recurrent falls   | 141 (6.9%)       |

The dataset is **imbalanced** — most visits have no fall. To handle this, we use class weights during training: `{0: 1, 1: 3, 2: 10}`, giving more importance to the rarer fall categories.

---

## 3. What Features Does the Model Use?

The model uses **46 raw features** (which become **52 after one-hot encoding** the categorical `RACE` column). These fall into several groups:

### Demographics & History
- `Age`, `SEX`, `RACE`, `No_of_years` (since diagnosis)
- `FamilyHistory`, `Resting Tremor present at diagnosis?`, `Rigidity present at diagnosis?`, etc.

### Motor & Clinical Scores
- `UPDRS_III_Total` (motor severity), `Gait`, `Postural_Stability`
- `Hoehn_And_Yahr_Stage` (disease stage), `MDS-UPDRS Part I Score`, `MDS-UPDRS PartIV score`

### Cognitive & Mood
- `MoCA Total Score` (cognitive), `Total Depression Score`
- `Daytime_Sleepiness`, `Urinary_Problems`

### Functional Ability
- `Able to get on and off toilet`, `Able to run errands and shop`, etc.
- `able_weighted_score` (composite)

### Longitudinal Delta Features
These capture **how the patient is changing over time** (key for personalization):
- `UPDRS_III_Delta`, `UPDRS_III_Baseline_Delta` — motor score changes
- `HY_Delta`, `HY_Baseline_Delta` — disease stage changes
- `MoCA_Delta`, `MoCA_Baseline_Delta` — cognitive changes
- `GDS_Delta`, `GDS_Baseline_Delta` — depression changes

### Excluded Columns (not used as features)
- `PATNO` — patient ID (used for grouping, not as a feature)
- `EVENT_ID`, `VISIT_NUM`, `TOTAL_VISITS` — metadata
- `Falls in next 12 months` — target variable

---

## 4. How Is the Data Split?

The split follows a strict protocol to ensure **no data leakage** (no patient appears in both train and test):

### Step 1: Separate single-visit vs. multi-visit patients

```
899 total patients
├── 290 single-visit patients  →  ALL go to Training Set
└── 609 multi-visit patients   →  Split 80/20 below
```

**Why?** Single-visit patients have no "Row 2" to evaluate on, so they can only contribute to training. But including them gives the model more diverse patient data to learn from.

### Step 2: Stratified split of multi-visit patients

The 609 multi-visit patients are split **80/20** into Train / Test, **stratified by the patient's maximum fall severity**. This ensures both sets have proportional representation of non-fallers, single fallers, and recurrent fallers.

```
609 multi-visit patients
├── 487 → Training Set  (80%)
└── 122 → Test Set      (20%)
```

### Final split

| Set   | Patients | Rows  |
|-------|----------|-------|
| Train | 777      | 1,715 |
| Test  | 122      | 340   |

**Important:** All rows for a given patient stay in the **same** set. A patient's data is never split across train and test.

---

## 5. What Is the "Row 2+" Evaluation Protocol?

This is the core idea that makes the evaluation fair for personalized models.

### The problem
Personalized models (like this one, or RNNs) need to **see a patient at least once** before they can make meaningful predictions. At a patient's very first visit, the model has zero patient-specific information — any prediction would just be the global average.

### The solution
We use each patient's **Row 1 (first visit) as a warm-up** and only evaluate predictions starting from **Row 2 onward**.

Here's what happens for a test patient with 4 visits:

```
Visit 1 (Row 1):  Forward pass → compute loss → update embedding → DO NOT record prediction
Visit 2 (Row 2):  Forward pass → RECORD prediction → compute loss → update embedding
Visit 3 (Row 3):  Forward pass → RECORD prediction → compute loss → update embedding
Visit 4 (Row 4):  Forward pass → RECORD prediction → compute loss → update embedding
```

This gives us **218 evaluation predictions** from the 122 test patients (340 total rows minus 122 warm-up rows).

**Note:** The non-personalized baselines in NB06 (Logistic Regression, XGBoost, SVC) also evaluate on Row 2+ only, to ensure a fair apples-to-apples comparison.

---

## 6. The Model Architecture

The **SimplePersonalizedModel** is a PyTorch neural network with this structure:

```
ŷ = softmax( W · x + b + U · eₚ )
```

| Component | What it is | Parameters |
|-----------|-----------|------------|
| `W`, `b`  | A global linear layer (`nn.Linear(52, 3)`) shared by all patients | 159 |
| `eₚ`      | A per-patient embedding vector (`nn.Embedding(777, 2)`) — one 2D vector per training patient | 1,554 |
| `U`       | A projection from embedding space to class logits (`nn.Linear(2, 3, bias=False)`) | 6 |
| **Total** | | **1,719** |

Think of it this way:
- **`W · x + b`** is logistic regression — the same prediction for any patient with the same clinical values
- **`U · eₚ`** is a patient-specific correction — a learned bias that shifts the prediction based on who the patient is

---

## 7. Training & Personalization

### Step 1: Joint Training (on the Training Set)

All components (`W`, `b`, `U`, and the 777 training patient embeddings) are trained **jointly** for 200 epochs using:
- **Loss:** `CrossEntropyLoss` with class weights `{0:1, 1:3, 2:10}`
- **Optimizer:** Adam (lr = 0.001)
- **Mode:** Full-batch (all 1,715 training rows at once)

### Step 2: Online Personalization (on the Test Set)

After training, the global weights are **frozen** — `W`, `b`, and `U` can no longer change.

For each of the 122 test patients:
1. Create a **brand new embedding** initialized to zeros: `e_test = [0, 0]`
2. Create a local optimizer: `SGD([e_test], lr=0.01)`
3. Process visits chronologically:
   - **Visit 1:** forward pass → loss → update `e_test` → skip prediction
   - **Visit 2+:** forward pass → **save prediction** → loss → update `e_test`

The embedding learns to capture this specific patient's deviation from the global average, using only their own visit history.

---

## 8. Results

### Classification Report (218 Row 2+ predictions)

| Class      | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|---------|
| No Fall    | 0.7778    | 0.5753 | 0.6614   | 146     |
| Single     | 0.2769    | 0.3158 | 0.2951   | 57      |
| Recurrent  | 0.2444    | 0.7333 | 0.3667   | 15      |
| **Macro avg** | **0.4330** | **0.5415** | **0.4411** | **218** |

### Key Metrics

| Metric | Value |
|--------|-------|
| **Macro F1** | 0.4411 |
| **ROC-AUC** (macro, OVR) | 0.7087 |
| Accuracy | 0.5183 |

### Confusion Matrix

```
                Predicted
              No Fall  Single  Recurrent
Actual  No Fall    84      44      18
        Single     23      18      16
        Recurrent   1       3      11
```

### Interpretation

- The model is best at identifying **recurrent fallers** (recall = 0.73) — this is clinically the most important class
- **No Fall** precision is strong (0.78), but recall is moderate (0.58)
- **Single Fall** is the hardest to predict (F1 = 0.30), which is expected — it's an intermediate category

**Important:** This prototype is a **proof of concept**, not a final model. The value is in demonstrating that the personalization framework works end-to-end. The architecture is intentionally simple (linear + 2D embedding) and has not been hyperparameter-tuned. Future work can build on this foundation with deeper networks, larger embeddings, and proper optimization.
