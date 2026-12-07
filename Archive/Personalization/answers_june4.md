# 1. Parameter Initialization and Updates (W, U, b)

Initially, $W$ (weights), $U$ (recurrent weights), and $b$ (biases) are not set to zero. Instead, they are initialized with random values drawn from a uniform distribution. Random initialization was to break symmetry, ensuring different nodes learn distinct features.

During training, these parameters are iteratively updated to minimize prediction error. Following a forward pass and loss calculation, backpropagation computes the gradients of the loss with respect to $W$, $U$, and $b$. Finally, an optimization algorithm (like Adam) adjusts the parameters in the opposite direction of the gradient ($\theta = \theta - \alpha \nabla \theta$) to gradually reduce the loss.

# 2. Baseline Comparisons and Detailed Per-Class Performance

Based on the latest evaluation notebooks, we have extracted the comprehensive performance metrics for the personalized model as well as non-personalized baselines. 

To directly assess the impact of personalization, we compare the **Personalized Model** against a **Logistic Regression** model (a standard linear approach without patient embeddings) trained on the same feature set. We also provide comparisons with advanced models like Random Forest (RF), XGBoost, and SVC. *(Note: MLP was not fully logged in the latest evaluation notebook outputs, but we can evaluate it next if required).*

### Overall Performance

| Model | Macro F1 | Macro ROC-AUC |
| :--- | :---: | :---: |
| **Personalized Model** | **0.4411** | **0.7087** |
| Logistic Regression (Linear) | 0.5141 | 0.7564 |
| Random Forest (RF) | 0.5498 | 0.7676 |
| XGBoost | 0.4417 | 0.7637 |
| SVC | 0.4609 | 0.7555 |

### Per-Class F1 Score

| Model | No Fall | Single Faller | Recurrent Faller |
| :--- | :---: | :---: | :---: |
| **Personalized Model** | **0.66** | **0.30** | **0.37** |
| Logistic Regression (Linear) | 0.73 | 0.39 | 0.43 |
| Random Forest (RF) | 0.74 | 0.43 | 0.48 |
| XGBoost | 0.83 | 0.23 | 0.26 |
| SVC | 0.69 | 0.43 | 0.27 |

### Per-Class ROC-AUC

| Model | No Fall | Single Faller | Recurrent Faller |
| :--- | :---: | :---: | :---: |
| **Personalized Model** | **0.7141** | **0.5420** | **0.8700** |
| Logistic Regression (Linear) | 0.7696 | 0.6080 | 0.8916 |
| Random Forest (RF) | 0.7694 | 0.6518 | 0.8814 |
| XGBoost | 0.7726 | 0.6381 | 0.8805 |
| SVC | 0.7644 | 0.6467 | 0.8555 |

# 3. Missing Rate Analysis and Imputation Strategy

The overall missing rate in the raw dataset was initially high (dropping rows with any NaN would have resulted in losing ~79% of the dataset). 



1. try to verfy imputed values, create a model with the current available values and try to predict the missing values and compare with our own imputed values, make a list of feature's data collection frequency
2. linear model to more sophisticated models (neural network)
6. 
7. 
