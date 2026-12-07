import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Cell 1
cells.append(nbf.v4.new_markdown_cell("# 05 Baseline Models (Binary Classification)\n\nThis notebook evaluates baseline models for the binary classification task: predicting `Falls in next 12 months`. It uses the engineered final dataset and applies hyperparameter optimization with regularization."))

# Cell 2
code = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV, train_test_split
from sklearn.metrics import classification_report, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from pandas.api.types import is_numeric_dtype

from sklearn.ensemble import ExtraTreesClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

sns.set_theme(style='whitegrid', palette='muted', font_scale=0.95)
pd.set_option('display.max_columns', None)"""
cells.append(nbf.v4.new_code_cell(code))

# Cell 3
cells.append(nbf.v4.new_markdown_cell("## 1. Data Loading and Preprocessing"))

# Cell 4
code = """# Load Data
DATA_PATH = '../data/Longitudinal_Final_Data_V4_engineered.csv'
df = pd.read_csv(DATA_PATH)

print(f"Total Rows: {len(df):,}")
print(f"Total Patients: {df['PATNO'].nunique():,}")
print("\\nTarget Variable Distribution:")
print(df['Falls in next 12 months'].value_counts(dropna=False))"""
cells.append(nbf.v4.new_code_cell(code))

# Cell 5
code = """TARGET_COL = 'Falls in next 12 months'
EXCLUDE = {'PATNO', 'EVENT_ID', 'VISIT_NUM', 'TOTAL_VISITS', TARGET_COL}

def get_data_split(df, target_col):
    row_counts = df.groupby('PATNO').size()
    single_row_patnos = row_counts[row_counts == 1].index.tolist()
    multi_row_patnos = row_counts[row_counts > 1].index.tolist()

    # Stratify by the maximum fall value of the patient to ensure balanced split
    patient_max_fall = df[df['PATNO'].isin(multi_row_patnos)].groupby('PATNO')[target_col].max()
    train_multi_patnos, test_multi_patnos = train_test_split(
        patient_max_fall.index.tolist(), test_size=0.20, random_state=42, stratify=patient_max_fall.values
    )

    train_patnos = single_row_patnos + train_multi_patnos
    test_patnos = test_multi_patnos

    train_df = df[df['PATNO'].isin(train_patnos)].copy()
    test_df = df[df['PATNO'].isin(test_patnos)].copy()

    return train_df, test_df

train_df, test_df = get_data_split(df, TARGET_COL)
print(f"Train patients: {train_df['PATNO'].nunique():,}, Test patients: {test_df['PATNO'].nunique():,}")
print(f"Train rows: {len(train_df):,}, Test rows: {len(test_df):,}")

feature_cols = [c for c in train_df.columns if c not in EXCLUDE]
cat_cols = [c for c in feature_cols if not is_numeric_dtype(train_df[c])]
num_cols = [c for c in feature_cols if c not in cat_cols]

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
], remainder='drop')

preprocessor.fit(train_df)

X_train = preprocessor.transform(train_df)
X_test = preprocessor.transform(test_df)

y_train = train_df[TARGET_COL].values
y_test = test_df[TARGET_COL].values

patno_train = train_df['PATNO'].values
patno_test = test_df['PATNO'].values
visit_train = train_df['VISIT_NUM'].values
visit_test = test_df['VISIT_NUM'].values

print(f"\\nX_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")"""
cells.append(nbf.v4.new_code_cell(code))

# Cell 6
cells.append(nbf.v4.new_markdown_cell("## 2. Evaluation Setup"))

# Cell 7
code = """def evaluate_binary_model(y_true, y_pred, patient_ids, visit_numbers, y_score=None, model_name="Model"):
    \"\"\"
    Evaluates the model specifically on Row 2+ to prevent data leakage 
    and outputs a standardized metrics table for binary classification.
    \"\"\"
    df_eval = pd.DataFrame({
        'PATNO': patient_ids,
        'VISIT_NUM': visit_numbers,
        'y_true': y_true,
        'y_pred': y_pred
    })
    
    if y_score is not None:
        df_eval['score'] = y_score
            
    df_eval = df_eval.sort_values(['PATNO', 'VISIT_NUM']).reset_index(drop=True)
    # Filter to only Row 2+ for each patient to simulate true longitudinal prediction
    df_eval = df_eval.groupby('PATNO').tail(-1).reset_index(drop=True)
    
    y_test_eval = df_eval['y_true'].values
    y_pred_eval = df_eval['y_pred'].values
    
    print(f"\\n=== FINAL EVALUATION REPORT: {model_name} (TEST SET ROW 2+) ===")
    print(classification_report(y_test_eval, y_pred_eval, target_names=['No Fall (0)', 'Fall (1)']))
    
    macro_f1 = f1_score(y_test_eval, y_pred_eval, average='macro')
    binary_f1 = f1_score(y_test_eval, y_pred_eval, average='binary')
    
    if y_score is not None:
        y_score_eval = df_eval['score'].values
        roc_auc = roc_auc_score(y_test_eval, y_score_eval)
        print(f"Test Set Macro F1: {macro_f1:.4f}")
        print(f"Test Set Binary F1: {binary_f1:.4f}")
        print(f"Test Set ROC-AUC: {roc_auc:.4f}")
    else:
        print(f"Test Set Macro F1: {macro_f1:.4f}")
        print(f"Test Set Binary F1: {binary_f1:.4f}")
        
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test_eval, y_pred_eval, 
        display_labels=['No Fall', 'Fall'], 
        cmap='Blues', normalize='true', ax=ax
    )
    ax.set_title(f'{model_name} Test Set: Normalized CM')
    plt.show()

# Define StratifiedGroupKFold for hyperparameter optimization
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_groups = patno_train"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 8
cells.append(nbf.v4.new_markdown_cell("## 3. Logistic Regression (with Regularization)"))

# Cell 9
code = """lr_model = LogisticRegression(solver='saga', random_state=42, class_weight='balanced', max_iter=5000)

lr_params = {
    'penalty': ['l1', 'l2', 'elasticnet'],
    'C': [0.001, 0.01, 0.1, 1, 10, 100],
    'l1_ratio': [0.2, 0.5, 0.8] # Only used if penalty='elasticnet'
}

search_lr = RandomizedSearchCV(
    lr_model, param_distributions=lr_params, n_iter=20,
    cv=sgkf, scoring='f1_macro', n_jobs=-1, random_state=42, verbose=1
)

print("Starting Logistic Regression Hyperparameter Optimization...")
search_lr.fit(X_train, y_train, groups=train_groups)

print(f"\\nBest CV Macro F1: {search_lr.best_score_:.4f}")
print("Best Params:", search_lr.best_params_)

best_lr = search_lr.best_estimator_
y_pred_lr = best_lr.predict(X_test)
y_score_lr = best_lr.predict_proba(X_test)[:, 1]

evaluate_binary_model(y_test, y_pred_lr, patno_test, visit_test, y_score=y_score_lr, model_name="Logistic Regression")"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 10
cells.append(nbf.v4.new_markdown_cell("## 4. XGBoost (with Regularization)"))

# Cell 11
code = """xgb_model = XGBClassifier(random_state=42, eval_metric='logloss', scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum())

xgb_params = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [3, 5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'min_child_weight': [1, 3, 5],
    'reg_alpha': [0, 0.1, 1, 10],   # L1 regularization
    'reg_lambda': [0.1, 1, 10, 100] # L2 regularization
}

search_xgb = RandomizedSearchCV(
    xgb_model, param_distributions=xgb_params, n_iter=20,
    cv=sgkf, scoring='f1_macro', n_jobs=-1, random_state=42, verbose=1
)

print("Starting XGBoost Hyperparameter Optimization...")
search_xgb.fit(X_train, y_train, groups=train_groups)

print(f"\\nBest CV Macro F1: {search_xgb.best_score_:.4f}")
print("Best Params:", search_xgb.best_params_)

best_xgb = search_xgb.best_estimator_
y_pred_xgb = best_xgb.predict(X_test)
y_score_xgb = best_xgb.predict_proba(X_test)[:, 1]

evaluate_binary_model(y_test, y_pred_xgb, patno_test, visit_test, y_score=y_score_xgb, model_name="XGBoost")"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 12
cells.append(nbf.v4.new_markdown_cell("## 5. Extra Trees Classifier (with Regularization properties)"))

# Cell 13
code = """et_model = ExtraTreesClassifier(random_state=42, class_weight='balanced')

et_params = {
    'n_estimators': [100, 300, 500],
    'max_depth': [5, 10, 20, None],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 5, 10], # Regularization-like property by restricting leaf size
    'max_features': ['sqrt', 'log2', None]
}

search_et = RandomizedSearchCV(
    et_model, param_distributions=et_params, n_iter=20,
    cv=sgkf, scoring='f1_macro', n_jobs=-1, random_state=42, verbose=1
)

print("Starting Extra Trees Hyperparameter Optimization...")
search_et.fit(X_train, y_train, groups=train_groups)

print(f"\\nBest CV Macro F1: {search_et.best_score_:.4f}")
print("Best Params:", search_et.best_params_)

best_et = search_et.best_estimator_
y_pred_et = best_et.predict(X_test)
y_score_et = best_et.predict_proba(X_test)[:, 1]

evaluate_binary_model(y_test, y_pred_et, patno_test, visit_test, y_score=y_score_et, model_name="Extra Trees")"""
cells.append(nbf.v4.new_code_cell(code))


# Cell 14
cells.append(nbf.v4.new_markdown_cell("## 6. Support Vector Classifier (SVC)"))

# Cell 15
code = """svc_model = SVC(probability=True, random_state=42, class_weight='balanced')

svc_params = {
    'C': [0.01, 0.1, 1, 10, 100], # Regularization parameter
    'kernel': ['linear', 'rbf', 'poly'],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
}

search_svc = RandomizedSearchCV(
    svc_model, param_distributions=svc_params, n_iter=20,
    cv=sgkf, scoring='f1_macro', n_jobs=-1, random_state=42, verbose=1
)

print("Starting SVC Hyperparameter Optimization...")
search_svc.fit(X_train, y_train, groups=train_groups)

print(f"\\nBest CV Macro F1: {search_svc.best_score_:.4f}")
print("Best Params:", search_svc.best_params_)

best_svc = search_svc.best_estimator_
y_pred_svc = best_svc.predict(X_test)
y_score_svc = best_svc.predict_proba(X_test)[:, 1]

evaluate_binary_model(y_test, y_pred_svc, patno_test, visit_test, y_score=y_score_svc, model_name="SVC")"""
cells.append(nbf.v4.new_code_cell(code))


nb['cells'] = cells

with open('05_Baseline_Models.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook 05_Baseline_Models.ipynb created successfully.")
