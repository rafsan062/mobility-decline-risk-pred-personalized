# Findings and Model Details: Fall Risk Prediction

## 1. Introduction and Objectives
The objective of this study was to predict falls in Parkinson's Disease (PD) patients over a 12-month horizon using longitudinal clinical data. We compared traditional global machine learning baselines against advanced, mathematically interpretable personalized models that leverage patient-specific embeddings and time-aware online adaptation.

## 2. Model Architectures

### 2.1 Baseline Global Models
We established global baseline models using all available clinical features without explicitly tracking patient identities across visits:
- **Logistic Regression (L1/L2 Penalized)**: A linear baseline optimized with class weighting.
- **Support Vector Classifier (SVC)**: A margin-based classifier using a linear kernel.
- **XGBoost & Extra Trees**: Non-linear, ensemble tree-based models capable of autonomously capturing complex feature interactions and thresholds.

### 2.2 Personalized Linear Model
To inject patient-specific history into predictions, we developed a personalized linear model formulated as:
$Prediction = \sigma(W \cdot x + U \cdot e_p + b)$
Where $W$ represents the global risk weights, and $e_p$ is a dynamically learned patient embedding updated via online Stochastic Gradient Descent (SGD) after each clinical visit. To combat the class imbalance, we implemented a custom PyTorch **Binary Focal Loss**, utilizing Optuna to tune the focusing parameter $\gamma$ and balancing parameter $\alpha$.

### 2.3 Explicit Non-Linear Personalized Model
To overcome the limitations of linearity while maintaining perfect interpretability, we explicitly engineered non-linear clinical terms before feeding them into the personalized model:
- **Polynomials**: E.g., $Age^2$ to capture exponential risk curves.
- **Interactions**: E.g., $Gait \times MoCA$ to capture compounded physical and cognitive decline.
- **Thresholds**: E.g., $UPDRS\_III > 30$ to capture severe clinical state transitions.

### 2.4 Advanced Interpretable Personalization (Neural GAMs & Poly-L1)
We evaluated two advanced interpretable architectures:
- **Massive Interaction Discovery (Poly-L1)**: An explosion of the feature space using 2nd-degree polynomials, forcefully pruned by an L1 (Lasso) penalty.
- **Neural Generalized Additive Models (Neural GAM)**: Individual two-layer neural networks (shape functions) applied exclusively to each continuous feature.
**Time-Decay Mechanism**: Both models utilized a time-decay factor $e^{-\lambda \Delta t}$, learning to naturally degrade the influence of the personalized embedding if the gap between clinical visits was too large.

## 3. Key Findings

### The "Cold Start" Personalization Challenge
Counter-intuitively, the global baselines (particularly SVC and Logistic Regression) outperformed the personalized models on the held-out Test set. The personalized models suffered from a "cold start" problem. Because test patients were completely unseen during training, their embeddings initialized at zero. For patients with very short clinical trajectories (e.g., only 2 visits), the online adaptation mechanism did not have enough historical gradient updates to construct a highly accurate personalized profile, causing the model to underperform relative to a fully optimized global baseline.

### Interpretability vs. Raw Power
While the Neural GAM failed to generalize to the test set (Macro F1: 0.5829), the **Explicit Non-Linear** model successfully improved upon the basic Linear Personalized model (Macro F1: 0.6273 vs 0.6210). This indicates that injecting explicit clinical logic (like polynomial age and Gait-MoCA interactions) successfully extracts non-linear predictive power without black-box Neural Network architectures.

### Future Directions
To fully realize the potential of longitudinal personalization, future iterations should abandon strict linearity and explore natively non-linear sequence models tailored for irregular visits (e.g., **RETAIN** or **T-LSTM**), or tree-based mixed effects models like **GPBoost** which do not require manual feature engineering.
