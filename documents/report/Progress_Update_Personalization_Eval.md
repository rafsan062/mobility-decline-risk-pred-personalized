# Progress Report: Personalization Evaluation for Fall-Risk Prediction

**Date:** July 16, 2026  
**Subject:** Update on baseline vs. personalized fall-risk modeling

## Summary of Recent Work

This period focused on rigorously testing whether **patient-level personalization** improves prospective fall prediction—especially **Fall recall**, which is clinically important. Starting from our linear personalized model, we introduced nonlinear neural variants, warm-start embeddings for cold-start patients, and a fair comparison against standard (non-personalized) machine learning models on the same prospective PPMI fall-risk task.

---

### 1. Modeling Framework: What Personalization Means Here

#### 1.1 Prediction task and notation

At each clinic visit $t$ for patient $p$, we observe a feature vector $x_{p,t}$ (motor scores, cognition, past falls, UPDRS Part II mobility items, etc.). The label $y_{p,t} \in \{0,1\}$ is whether the patient reports **any falls in the next ~12 months** (prospective target; visit pairs restricted to a 9–15 month gap).

All models output a fall probability via a sigmoid $\sigma(\cdot)$:

$$
\hat{y}_{p,t} = \sigma\big(\ell_{p,t}\big),
$$

where $\ell_{p,t}$ is a real-valued **logit** produced by the model.

**Static models** (logistic regression, XGBoost, Extra Trees, SVC) map $x_{p,t} \mapsto \ell_{p,t}$ with **no patient-specific parameters**. The same weights apply to every patient.

**Personalized models** add a low-dimensional patient vector $e_p$ (the **embedding**) so predictions can adapt to the individual.

---

#### 1.2 Starting point: linear personalized model

Our earlier personalized baseline (Pipeline notebook 06) is:

$$
\ell_{p,t} = W x_{p,t} + U e_p + b.
$$

| Symbol | Meaning |
| :--- | :--- |
| $x_{p,t}$ | Clinical features at the current visit |
| $W$ | Global linear weights (shared across patients) |
| $e_p$ | Patient-specific embedding vector |
| $U$ | Maps the embedding to a logit residual |
| $b$ | Global bias |
| $\sigma$ | Sigmoid → fall probability |

Intuition: $W x$ is the population-level clinical score; $U e_p$ is a patient-specific offset (“this person is riskier/safer than the average patient with the same $x$”).

---

#### 1.3 How $e_p$ is learned (training vs test)

**During training**, each training patient has a row in an embedding table (like a lookup of learned vectors). The table and $W,U$ are optimized jointly on the training set.

**At test time**, the patient is unseen, so there is no table entry. We therefore:

1. **Initialize** an embedding $e$ for that patient (see warm-start below).
2. Freeze the global network weights.
3. For each visit in order: predict $\hat{y}$, then take one gradient step on **only** $e$ using the observed label (online adaptation).
4. Score visits from the second visit onward (row 2+), so personalization has at least one prior observation.

This is the personalization mechanism we are testing against static ML.

---

#### 1.4 Cold start and the warm-start network $g_\phi$

If we initialize $e = 0$ at test time, the first visits behave like a purely global model, and with only ~2–4 visits total there is little time for online updates to help.

We therefore train a small network $g_\phi$ (parameters $\phi$) that **proposes an initial embedding from features**:

$$
e_{p,0} = g_\phi(x_{p,0}),
$$

typically from the patient’s first visit features $x_{p,0}$.

During training we also align $g_\phi$ to the learned embedding table with an auxiliary loss (mean squared error), so $g_\phi$ learns to imitate useful patient vectors from clinical appearance alone. At test time we start from this warm start, then continue online updates of $e$.

---

#### 1.5 Nonlinear variants we implemented

Because a linear $W x$ may miss clinical interactions, we tested several neural extensions. Below, $f_\theta$ denotes a neural network with parameters $\theta$ (an **MLP**: multilayer perceptron — stacked linear layers with nonlinear activations such as ReLU).

**A. Additive personalized ANN**

$$
\ell_{p,t} = f_\theta(x_{p,t}) + U e_p.
$$

Here $f_\theta$ replaces the linear map $W x$ with a nonlinear global risk head. Personalization is still an **additive residual** via $e_p$ (a shift in logit space).

**B. Concat-MLP (nonlinear personalization)**

$$
\ell_{p,t} = \mathrm{MLP}_\theta\big([x_{p,t};\, e_p]\big).
$$

$[x; e]$ means concatenate features and embedding, then pass through an MLP. Because of hidden nonlinear layers, the **effect of clinical features can depend on** $e_p$ (true interaction), not only a constant offset.

**C. FiLM (Feature-wise Linear Modulation)**

$$
h = \mathrm{MLP}_x(x), \qquad
(\gamma, \beta) = W_e e_p, \qquad
\ell = w^\top(\gamma \odot h + \beta) + b.
$$

| Symbol | Meaning |
| :--- | :--- |
| $h$ | Hidden representation of clinical features |
| $\gamma, \beta$ | Scale and shift vectors produced from $e_p$ |
| $\odot$ | Element-wise multiply |

Intuition: the embedding **reweights** the patient’s clinical representation instead of only adding a bias.

**D. Embedding initialization bake-off** (same Concat-MLP backbone)

| Protocol | Test-time start for $e$ | Online update |
| :--- | :--- | :--- |
| `zero` | $e = 0$ | SGD on $e$ |
| `warm` | $e = g_\phi(x_0)$ | SGD on $e$ |
| `proto` | $e =$ mean embedding of a similar training-patient cluster | SGD on $e$ |
| `warm_shrink` | $e = g_\phi(x_0)$ | SGD on $e$, plus pull back toward that initial $e_0$ |

**Finding from these architecture/init experiments:** performance was very similar across Concat vs FiLM and across init protocols. Probability differences across inits were small, suggesting the model mainly uses visit-level $x$, with limited extra signal in $e$.

---

#### 1.6 Models used in the final static vs personalized comparison

For the head-to-head evaluation (after adding MDS-UPDRS Part II features), we compare:

**Static (no patient embedding)**
- Logistic Regression  
- XGBoost  
- Extra Trees  
- Support Vector Classifier (SVC)  

**Personalized (online $e$, warm start)**
- Linear personalized model ($W x + U e$)  
- Concat-MLP personalized model ($\mathrm{MLP}([x; e])$)  

**Reference heuristic**
- Predict future fall if the patient reported falls in the past 12 months  

We also ran a **history-aware** variant where both static logistic regression and personalized Concat-MLP receive previous-visit features and the previous fall label as additional inputs (explicit short history, separate from the embedding).

---

### 2. Quantitative Results (Test Set, Row 2+)

All tables use the **same held-out test patients**, leakage-safe preprocessing, and MDS-UPDRS Part II features. Evaluation is restricted to **row 2+** visits per patient (**n = 307** test rows; Fall prevalence about 30%). Predictions use the standard decision rule $\hat{y} = 1$ if predicted probability $\ge 0.5$.

Raw exports: `Pipeline_Personalization_Eval/results/`.

#### 2.1 Overall comparison

| Model | Type | Fall Recall | Fall Precision | Fall F1 | Macro F1 | ROC-AUC | Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extra Trees | Static | 0.560 | 0.495 | 0.526 | **0.653** | **0.747** | 0.700 |
| Logistic Regression | Static | **0.637** | 0.443 | 0.523 | 0.626 | 0.729 | 0.655 |
| SVC | Static | 0.505 | 0.474 | 0.489 | 0.632 | 0.740 | 0.687 |
| XGBoost | Static | 0.549 | 0.413 | 0.472 | 0.597 | 0.710 | 0.635 |
| Concat-MLP + online $e$ | Personalized | 0.593 | 0.462 | 0.519 | 0.636 | 0.735 | 0.674 |
| Linear + online $e$ | Personalized | 0.495 | 0.484 | 0.489 | 0.635 | 0.715 | 0.694 |
| Past falls → future falls | Naive heuristic | 0.495 | **0.570** | **0.529** | **0.675** | 0.668 | **0.739** |

**Takeaway:** Personalized models land in the same performance band as strong static models. Concat-MLP improves Fall recall over the linear personalized model (0.593 vs 0.495) but does not clearly beat the best static Fall recall (logistic regression, 0.637). The naive past-falls rule has the highest Macro F1 / accuracy here, but **lower Fall recall and ROC-AUC** than several learned models.

#### 2.2 Subgroup analysis — no prior falls vs prior falls

Personalization is most interesting when the naive past-falls rule is weak (patients with **no** prior falls).

| Model | Subgroup | n | Fall Recall | Fall Precision | Macro F1 | ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | No prior falls | 228 | **0.413** | 0.288 | 0.562 | 0.680 |
| Concat-MLP (personalized) | No prior falls | 228 | 0.370 | 0.304 | 0.571 | **0.693** |
| Linear (personalized) | No prior falls | 228 | 0.326 | 0.341 | 0.585 | 0.673 |
| Extra Trees | No prior falls | 228 | 0.239 | 0.282 | 0.545 | 0.685 |
| Extra Trees | Prior falls | 79 | **0.889** | 0.625 | 0.571 | 0.659 |
| Logistic Regression | Prior falls | 79 | 0.867 | 0.600 | 0.521 | 0.618 |
| Concat-MLP (personalized) | Prior falls | 79 | 0.822 | 0.607 | 0.541 | 0.615 |
| Linear (personalized) | Prior falls | 79 | 0.667 | 0.612 | 0.554 | 0.610 |

**Takeaway:** On **no prior falls**, personalized Concat-MLP is competitive on AUC but does **not** beat static logistic regression on Fall recall. On **prior falls**, static tree/logistic models remain strong; personalization does not dominate.

#### 2.3 History-aware static vs personalized

| Model | Fall Recall | Fall Precision | Fall F1 | Macro F1 | ROC-AUC | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static logistic + history | **0.648** | 0.450 | 0.532 | 0.633 | 0.723 | 0.661 |
| Personalized Concat-MLP + history | 0.582 | **0.491** | **0.533** | **0.654** | **0.740** | **0.697** |

**Takeaway:** Giving both arms explicit previous-visit information helps, but personalization still does not clearly win on Fall recall; it is slightly better on Macro F1 / AUC / accuracy in this setting.

---

### 3. Main Result (Current Verdict)

> **Personalization is roughly tied with the best static models on Fall recall and overall discrimination.**  
> Online patient embeddings and nonlinear personalization did **not** produce a clear, consistent improvement over well-tuned non-personalized ML on this PPMI visit structure.

In short:
- Concat-MLP personalization helps relative to the simpler linear personalized model, but not enough to beat the best static baselines on Fall recall.
- Architecture and embedding-initialization variants behaved similarly, consistent with limited usable signal in $e$ given short visit histories.

This is an informative null-leaning result for the personalization hypothesis under sparse longitudinal follow-up, rather than an incomplete experiment.

---

### 4. Interpretation and Implications

Likely reasons personalization has not pulled ahead:

1. **Short within-patient histories** — often only 1–2 online updates of $e$ before evaluation  
2. **Strong visit-level predictors** — especially past falls and motor scores in $x$  
3. **Limited residual signal** for the embedding after a good global model has already used $x$

For the thesis narrative, this supports framing personalization as a tested hypothesis with transparent evidence on the current data regime, rather than as an assumed improvement.
