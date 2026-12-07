### 1. The Methodological Foundation: Wörtwein et al. (2023)
*Neural Mixed Effects for Nonlinear Personalized Predictions*

*   Standard neural networks treat every row as a stranger. This paper proves you can mathematically separate "person-generic" (global) trends from "person-specific" (individual) baselines by putting an embedding layer directly inside the neural network.
*   **How our approach differs/compares:** 
    *   **The Connection:** We are directly adopting this architecture (our $W \cdot x + U \cdot e_p + b$ formula is exactly Figure 2d).
    *   **The Difference:** We are adapting this architecture for **sparse, irregularly sampled, clinical EHR data** where we must handle complex missingness and strictly prospective 1-year prediction windows.

### 2. The Clinical Application (and Warning): Tong et al. (2026)
*Modeling Parkinson’s Disease Progression Using Longitudinal Voice Biomarkers*

*   This paper literally attempts to use Neural Mixed Effects (NME) to track Parkinson's Disease. However, they found that deep learning/NME *failed* and performed worse than traditional statistics (GAMM/LMM). 
*   **How our approach differs/improves:** 
    *   LMM forces everything into rigid straight lines.
    *   GAMM (which Tong et al. used successfully) improves on this by using 'splines' to draw smooth, flexible curves for features over time.
    *   Our NME approach replaces those splines with a Deep Neural Network.
    *   Tong et al. failed because they applied a data-hungry neural network to a tiny 42-patient pilot study. **We have over 600 multi-visit patients in the PPMI dataset.** Our dataset is large enough to actually support the theoretical flexibility of NME. Furthermore, they only did regression (interpolating UPDRS scores); we are doing a much more actionable clinical task: **binary prospective fall classification.**

### 3. The Adaptation/Testing Strategy: Finn et al. (2017) - "MAML"
*Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks*

*   How do you teach an AI to learn a new task (or a new patient) using only 1 or 2 data points? MAML trains the global weights so that they are "primed" to be rapidly fine-tuned via gradient descent the second a new user appears.
*   **How our approach differs/improves:** 
    *   **The Connection:** Our "Online Testing Loop" (where Patient E walks in, and we use Visit 1 to update their embedding before predicting Visit 2) is fundamentally a Meta-Learning/Few-Shot adaptation. 
    *   **The Improvement (Clinical Safety):** MAML updates the *entire network* for a new user. **Our approach is safer:** we *freeze* the global clinical rules ($W$) and *only* fine-tune the patient embedding ($e_p$). We get the fast adaptation of MAML without sacrificing the stability of the global medical knowledge.

