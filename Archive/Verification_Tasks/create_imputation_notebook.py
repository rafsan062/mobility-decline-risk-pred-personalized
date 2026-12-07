import json
import os
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Imputation Validity Check: Construct Validity (Strict FFill across Core Profile)\n",
    "This notebook systematically verifies our forward-fill imputation strategy against 3 standard machine learning models:\n",
    "- `missForest` (IterativeImputer with RandomForest)\n",
    "- `BayesianRidge` (IterativeImputer)\n",
    "- `KNNImputer`\n",
    "\n",
    "We dynamically identify the Top 8 clinical features with the most successfully forward-filled values, and strictly evaluate only those precise biological carryovers."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.experimental import enable_iterative_imputer\n",
    "from sklearn.impute import IterativeImputer, KNNImputer\n",
    "from sklearn.ensemble import RandomForestRegressor\n",
    "from sklearn.linear_model import BayesianRidge\n",
    "from sklearn.metrics import mean_absolute_error\n",
    "from scipy.stats import pearsonr\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# Step 1: Load Data\n",
    "raw_path = '../Longitudinal_Final_Data_V3.csv'\n",
    "df_raw = pd.read_csv(raw_path)\n",
    "\n",
    "# Sort to ensure chronological order for ffill\n",
    "df_raw = df_raw.sort_values(by=['PATNO', 'VISIT_NUM']).reset_index(drop=True)\n",
    "print(f\"Raw dataset shape: {df_raw.shape}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 2: Dynamically Identify the Top 8 ffill Features\n",
    "exclude_cols = ['PATNO', 'EVENT_ID', 'VISIT_NUM', 'TOTAL_VISITS', 'Months_to_next_visit', 'Age', 'No_of_years']\n",
    "num_cols = df_raw.select_dtypes(include=[np.number]).columns\n",
    "candidate_cols = [c for c in num_cols if c not in exclude_cols and 'delta' not in c.lower()]\n",
    "\n",
    "ffill_counts = {}\n",
    "for col in candidate_cols:\n",
    "    orig_nan_mask = df_raw[col].isna()\n",
    "    ffill_series = df_raw.groupby('PATNO')[col].ffill()\n",
    "    strict_ffill_mask = orig_nan_mask & ffill_series.notna()\n",
    "    ffill_counts[col] = strict_ffill_mask.sum()\n",
    "\n",
    "top_features_series = pd.Series(ffill_counts).sort_values(ascending=False)\n",
    "top_8_features = top_features_series.head(8).index.tolist()\n",
    "\n",
    "print(\"Top 8 features by strict ffill successfully recovered rows:\")\n",
    "display(top_features_series.head(8))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 3: Prepare the 3 Verifier Models\n",
    "imputers = {\n",
    "    'missForest': IterativeImputer(estimator=RandomForestRegressor(n_estimators=50, random_state=42), random_state=42, max_iter=10),\n",
    "    'BayesianRidge': IterativeImputer(estimator=BayesianRidge(), random_state=42, max_iter=10),\n",
    "    'KNN': KNNImputer(n_neighbors=5)\n",
    "}\n",
    "\n",
    "base_subset = ['Age', 'Total Depression Score', 'BMI', 'UPDRS_III_Total']"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 4: Predict, Compare, and Plot for the Top 8 Features\n",
    "for feature in top_8_features:\n",
    "    print(f\"\\n{'='*60}\\nEvaluating: {feature}\\n{'='*60}\")\n",
    "    \n",
    "    # Prepare feature subset\n",
    "    subset_cols = list(set(base_subset + [feature]))\n",
    "    df_subset = df_raw[subset_cols].copy()\n",
    "    \n",
    "    # Isolate strict ffill target rows\n",
    "    orig_nan_mask = df_raw[feature].isna()\n",
    "    ffill_series = df_raw.groupby('PATNO')[feature].ffill()\n",
    "    strict_ffill_mask = orig_nan_mask & ffill_series.notna()\n",
    "    valid_rows = strict_ffill_mask.sum()\n",
    "    \n",
    "    ffill_vals = ffill_series[strict_ffill_mask]\n",
    "    \n",
    "    # Setup Figure\n",
    "    fig, axes = plt.subplots(1, 3, figsize=(20, 6))\n",
    "    fig.suptitle(f\"{feature} Imputation Validity (n={valid_rows} strict ffill rows)\", fontsize=18)\n",
    "    \n",
    "    for i, (model_name, imputer) in enumerate(imputers.items()):\n",
    "        # Fit and predict\n",
    "        imputed_array = imputer.fit_transform(df_subset)\n",
    "        df_imputed = pd.DataFrame(imputed_array, columns=subset_cols)\n",
    "        model_preds = df_imputed.loc[strict_ffill_mask, feature]\n",
    "        \n",
    "        # Calculate Metrics\n",
    "        mae = mean_absolute_error(ffill_vals, model_preds)\n",
    "        if ffill_vals.std() == 0 or model_preds.std() == 0:\n",
    "            corr, p_val = 0, 1\n",
    "        else:\n",
    "            corr, p_val = pearsonr(ffill_vals, model_preds)\n",
    "            \n",
    "        # Visualization (with Jitter for overlapping ordinal points)\n",
    "        ax = axes[i]\n",
    "        \n",
    "        # Calculate small jitter based on data range (using ~2% of range)\n",
    "        x_range = model_preds.max() - model_preds.min()\n",
    "        y_range = ffill_vals.max() - ffill_vals.min()\n",
    "        jitter_x = np.random.normal(0, max(0.01, 0.02 * x_range), size=len(model_preds))\n",
    "        jitter_y = np.random.normal(0, max(0.01, 0.02 * y_range), size=len(ffill_vals))\n",
    "        \n",
    "        # Plot scatter with jitter and alpha\n",
    "        sns.scatterplot(x=model_preds + jitter_x, y=ffill_vals + jitter_y, \n",
    "                        alpha=0.4, color='teal', edgecolor='w', ax=ax, s=40)\n",
    "        \n",
    "        # 45-degree Perfect Agreement line\n",
    "        min_val = min(model_preds.min(), ffill_vals.min())\n",
    "        max_val = max(model_preds.max(), ffill_vals.max())\n",
    "        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Agreement (y=x)')\n",
    "        \n",
    "        # Formatting\n",
    "        ax.set_title(f\"{model_name}\\nMAE: {mae:.3f} | Pearson r: {corr:.3f}\", fontsize=15)\n",
    "        ax.set_xlabel(f\"{model_name} Prediction\", fontsize=13)\n",
    "        ax.set_ylabel(\"Forward-Filled Value (ffill)\", fontsize=13)\n",
    "        ax.legend()\n",
    "        ax.grid(True, linestyle='--', alpha=0.6)\n",
    "        \n",
    "    plt.tight_layout(rect=[0, 0.03, 1, 0.95])\n",
    "    plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

out_notebook = "02_Imputation_Validity_Check.ipynb"

with open(out_notebook, "w") as f:
    json.dump(notebook, f, indent=2)

print("Notebook generated successfully. Now executing it via nbformat...")

with open(out_notebook) as f:
    nb = nbformat.read(f, as_version=4)

ep = ExecutePreprocessor(timeout=1200, kernel_name='python3')

try:
    ep.preprocess(nb, {'metadata': {'path': './'}})
    print("Notebook executed successfully.")
except Exception as e:
    print(f"Error executing notebook: {e}")

with open(out_notebook, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
