# Pipeline_Personalization_Eval

Focused study: **does personalization improve fall prediction and Fall recall?**

## Run order

From `notebooks/`:

1. `01_Dataset_With_PartII.ipynb` — merge UPDRS Part II  
2. `02_Static_Threshold_Recall.ipynb` — static models + recall thresholds  
3. `03_Personalized_Threshold_Recall.ipynb` — linear / concat personalized + recall thresholds  
4. `04_Subgroup_PastFalls.ipynb` — no-prior-falls vs prior-falls  
5. `05_History_Aware_Models.ipynb` — explicit history vs personalized  
6. `06_Compare_All.ipynb` — leaderboard + verdict  

Results land in `results/` (`metrics_*.csv`, `preds_*.csv`).

## Design notes

- Leakage-safe imputation via `preprocess.py` (train-only fill stats)  
- Same patient split seed (`42`) across notebooks  
- Primary metrics: **Fall recall**, Fall precision, Macro F1, ROC-AUC  
