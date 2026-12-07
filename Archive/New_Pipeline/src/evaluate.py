import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, f1_score, roc_auc_score, confusion_matrix

def evaluate_model(y_true, y_pred, patient_ids, visit_numbers, y_score=None):
    """
    Evaluates the model specifically on Row 2+ to prevent data leakage 
    and output a standardized metrics table.
    """
    df = pd.DataFrame({
        'PATNO': patient_ids,
        'VISIT_NUM': visit_numbers,
        'y_true': y_true,
        'y_pred': y_pred
    })
    
    if y_score is not None:
        if len(y_score.shape) == 2:
            for i in range(y_score.shape[1]):
                df[f'score_{i}'] = y_score[:, i]
        else:
            df['score'] = y_score
            
    df = df.sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)
    df_eval = df.groupby('PATNO').tail(-1).reset_index(drop=True)
    
    y_test = df_eval['y_true'].values
    y_pred_eval = df_eval['y_pred'].values
    
    print("\n=== FINAL EVALUATION REPORT (TEST SET ROW 2+) ===")
    print(classification_report(y_test, y_pred_eval, target_names=['No Fall','Single','Recurrent']))
    
    macro_f1 = f1_score(y_test, y_pred_eval, average='macro')
    
    if y_score is not None and len(y_score.shape) == 2:
        y_score_eval = df_eval[[f'score_{i}' for i in range(y_score.shape[1])]].values
        try:
            roc_auc = roc_auc_score(y_test, y_score_eval, multi_class='ovr', average='macro')
            roc_auc_per_class = roc_auc_score(y_test, y_score_eval, multi_class='ovr', average=None)
            print(f"Test Set Macro F1: {macro_f1:.4f}")
            print(f"Test Set ROC-AUC: {roc_auc:.4f}")
            print(f"Test Set Per-Class ROC-AUC: {np.round(roc_auc_per_class, 4)}")
            return macro_f1, roc_auc
        except ValueError:
            pass
            
    print(f"Test Set Macro F1: {macro_f1:.4f}")
    return macro_f1
