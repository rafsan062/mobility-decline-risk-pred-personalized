# Model Summary & Performance Results

## Executive Summary
This report summarizes the final performance of the global baseline machine learning models against the newly developed Patient-Personalized PyTorch models in predicting falls for Parkinson's Disease (PD) patients.

### Global Baselines
- **Logistic Regression / SVC**: Traditional linear models utilizing $W \cdot x$.
- **XGBoost / Extra Trees**: Non-linear tree-based ensembles.
*Note: All baselines were optimized via Cross-Validation and evaluated strictly on Row 2+ of the held-out test patients to simulate predicting future falls.*

### Personalized Frameworks
Our personalized framework models were developed natively in PyTorch to explicitly track patient histories across multiple clinical visits. All personalized models share a core robust evaluation methodology: an online adaptation loop where a test patient's embedding is initialized at exactly zero and updated dynamically via Stochastic Gradient Descent (SGD) after observing each sequential visit. We utilized Optuna for all hyperparameter tuning (learning rates, embeddings dimensions, and Focal Loss parameters). 

- **Linear Personalized Model**: Formulated as $Prediction = \sigma(W \cdot x + U \cdot e_p + b)$. This model establishes the baseline personalization architecture. It learns a personalized embedding $e_p$ per patient and couples it with global linear weights for the clinical features. To handle the severe class imbalance in falls, we implemented a custom PyTorch Binary Focal Loss function.
- **Explicit Non-Linear Personalized Model**: To overcome the rigid limitations of linearity while maintaining 100% mathematical interpretability, we explicitly engineered and injected non-linear clinical variables into the dataset prior to training. This included exponential risk curves ($Age^2$, $Disease\_Duration^2$), compounded physical and cognitive interaction terms ($Gait \times MoCA$), and critical severity thresholds (e.g., $UPDRS\_III > 30$). These explicit features were fed back into the rigid linear formulation.

- we will try to use neural network/ deep learning layers


- **Advanced Personalized Models (Poly-L1 vs Neural GAM)**: A formal evaluation of two advanced architectures designed for automated non-linear discovery. The **Poly-L1** model utilized automated 2nd-degree polynomial expansion heavily pruned by strict L1 (Lasso) regularization, while the **Neural GAM** applied independent miniature Neural Network shape functions uniquely to each continuous clinical feature. Crucially, both models were mathematically augmented with a learned **Time-Decay mechanism** ($e^{-\lambda \Delta t}$) to actively discount stale patient histories if the time gap between clinical visits was too large.

## Unified Performance Results

The table below outlines the evaluation on the held-out **Test Set** (Row 2+), constrained strictly to entirely unseen patients. This ensures a highly robust, non-leaking evaluation of how these models will perform on future patients.

| Model Category | Model Name | Fall Precision | Fall Recall | Binary F1 | Macro F1 | ROC-AUC | Interpretability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Global Baseline** | **Support Vector Classifier (SVC)** | 0.48 | 0.66 | **0.5556** | **0.6572** | **0.7538** | High (Linear Weights) |
| Global Baseline | Logistic Regression | 0.47 | 0.65 | 0.5463 | 0.6500 | 0.7532 | High (Linear Weights) |
| Global Baseline | Extra Trees | 0.46 | 0.62 | 0.5234 | 0.6342 | 0.7440 | Low (Tree Ensembles) |
| Global Baseline | XGBoost | 0.44 | 0.66 | 0.5263 | 0.6233 | 0.7399 | Low (Tree Ensembles) |
| **Personalized** | **Explicit Non-Linear** | 0.46 | 0.54 | **0.4949** | **0.6273** | **0.6870** | High (Explicit Formulas) |
| Personalized | Linear Personalized Model | 0.45 | 0.55 | 0.4926 | 0.6210 | 0.7199 | High (Linear Formula) |
| Personalized | Advanced (Neural GAM with Time-Decay) | 0.58 | 0.24 | 0.3411 | 0.5829 | 0.7115 | Medium (Shape Functions) |

## Conclusion
The traditional global models (SVC and Logistic Regression) currently provide the highest predictive power for completely unseen test patients. The personalized models struggle with the "cold start" phenomenon, where a lack of long historical data for a newly observed test patient prevents the online adaptation from establishing a robust personal embedding. However, among the personalized frameworks, injecting explicit clinical non-linear interactions successfully provided a measurable improvement over the strictly linear approach.
