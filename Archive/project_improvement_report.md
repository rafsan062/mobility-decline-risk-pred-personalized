# PD Fall Risk: Modeling Improvement Report

## 1. Benchmarking the Strict Baseline
We first tested the predictive power of Devi's original clinical features on our new **10-year longitudinal task** (predicting falls in the next 12 months).

**Results (Notebook 04 - 10-Fold CV):**
*   **Macro F1**: 0.517
*   **ROC-AUC**: 0.714
*   **Recurrent Faller Recall**: 54% (Catching half of high-risk patients)
*   **Challenge**: Low precision (31%) leads to many false alarms using only static scores.

---

## 2. Impact of Engineered "Delta" Features
We then tested an **Engineered Set** (Notebook 05) which includes temporal "Deltas" (rate of change in scores between visits).

**Performance Comparison:**
| Feature Set | Count | Macro F1 | ROC-AUC | Recurrent Prec. |
| :--- | :---: | :---: | :---: | :---: |
| **Strict Baseline** | 20 | 0.517 | 0.714 | 0.31 |
| **Engineered Set** | **48** | **0.556** | **0.784** | **0.48** |

**Takeaway**: Capturing the *velocity* of decline (Deltas) significantly improved the model's reliability, boosting precision for high-risk patients by **17%**.

---

## 3. Next Steps: More Features or New Architecture?
The success of engineered Deltas suggests we can still squeeze more signal out of the raw data.

**Key Question**: Should we extract **more granular item-level features** (e.g., specific motor tremors, gait instability, autonomic symptoms) before moving to the complex **Personalization Architecture**?

**Planned Actions:**
1.  **Granular Extraction**: Pull item-level scores from MDS-UPDRS raw files to identify specific symptom clusters.
2.  **Two-Stage Pipeline**: Implement a "Any Fall vs. No Fall" binary filter to improve final precision.
3.  **Feasibility Check**: Determine if item-level depth can push performance to 0.60+ Macro F1.

---

**Strategic Note**: It is important to remember that while we used Devi's original feature set for the baseline, the **model architecture and dataset are fundamentally different**. We are operating in a longitudinal, multi-visit context rather than a single snapshot. Because of this shift in modeling task, the original feature importance may vary, justifying further experimentation with more granular features before committing to architecture changes.
