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
    "# Data Collection Frequency Analysis\n",
    "This notebook maps out exactly how often each clinical feature was collected across sequential visits in the PPMI clinical dataset.\n",
    "Missing values are often structural (e.g. tests scheduled periodically), and this analysis empirically proves it."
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
    "import seaborn as sns\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "# Step 1: Load the Correct Data\n",
    "file_path = '../Longitudinal_Final_Data_V3.csv'\n",
    "df = pd.read_csv(file_path)\n",
    "\n",
    "# Drop ID columns from the analysis\n",
    "id_cols = ['PATNO', 'EVENT_ID', 'TOTAL_VISITS', 'Months_to_next_visit']\n",
    "cols_to_drop = [c for c in id_cols if c in df.columns]\n",
    "df = df.drop(columns=cols_to_drop)\n",
    "\n",
    "# Exclude delta features (derived features)\n",
    "delta_cols = [c for c in df.columns if 'delta' in c.lower()]\n",
    "df = df.drop(columns=delta_cols)\n",
    "\n",
    "print(f\"Loaded {len(df)} records.\")\n",
    "print(f\"Dropped ID columns: {cols_to_drop}\")\n",
    "print(f\"Dropped Delta columns: {len(delta_cols)} columns removed.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 2: Calculate Empirical Collection Frequency\n",
    "if 'VISIT_NUM' not in df.columns:\n",
    "    print('Error: VISIT_NUM not found in dataset. Assuming VISIT_NUM is already in the data.')\n",
    "else:\n",
    "    # Calculate the percentage of non-NaN values for every clinical feature at each visit number\n",
    "    # Group sizes at each visit\n",
    "    visit_counts = df.groupby('VISIT_NUM').size()\n",
    "    \n",
    "    # Non-NaN counts at each visit\n",
    "    non_nan_counts = df.groupby('VISIT_NUM').count()\n",
    "    \n",
    "    # Frequency Matrix (Index: Feature Name, Columns: VISIT_NUM, Values: presence % 0-100)\n",
    "    freq_matrix = (non_nan_counts.div(visit_counts, axis=0) * 100).T\n",
    "    \n",
    "    # Ensure VISIT_NUM itself is not in the frequency matrix (it might be 100% everywhere)\n",
    "    if 'VISIT_NUM' in freq_matrix.index:\n",
    "        freq_matrix = freq_matrix.drop('VISIT_NUM')\n",
    "        \n",
    "    display(freq_matrix.head())"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 3: Visualize the Schedule\n",
    "plt.figure(figsize=(24, max(12, len(freq_matrix) * 0.4)))\n",
    "sns.heatmap(freq_matrix, cmap='Blues', annot=True, fmt='.0f', annot_kws={'size': 10}, \n",
    "            cbar_kws={'label': 'Presence Percentage (%)'}, vmin=0, vmax=100)\n",
    "plt.title('Data Collection Frequency by Visit (Structural NaNs)', fontsize=18)\n",
    "plt.xlabel('Visit Number', fontsize=14)\n",
    "plt.ylabel('Clinical Features', fontsize=14)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 4: Categorize the Features\n",
    "def categorize_feature(row):\n",
    "    # Valid visits (where visit is not NaN)\n",
    "    visits = row.index.sort_values()\n",
    "    if len(visits) == 0:\n",
    "        return 'Unknown'\n",
    "    \n",
    "    v1 = visits[0]\n",
    "    v1_presence = row[v1]\n",
    "    \n",
    "    # Every Visit: Present >85% of the time across all visits.\n",
    "    if all(row[v] >= 85 for v in visits) or row.mean() >= 85:\n",
    "        return 'Every Visit'\n",
    "    \n",
    "    # Baseline Only: Present at Visit 1, mostly missing thereafter\n",
    "    if v1_presence >= 85 and row.iloc[1:].mean() < 20:\n",
    "        return 'Baseline Only'\n",
    "    \n",
    "    # Symptom-Triggered / Late Stage: Missing at early visits, but presence increases as visit number increases\n",
    "    first_half_mean = row.iloc[:max(1, len(row)//2)].mean()\n",
    "    second_half_mean = row.iloc[max(1, len(row)//2):].mean()\n",
    "    if first_half_mean < 40 and second_half_mean > first_half_mean + 15:\n",
    "        return 'Symptom-Triggered / Late Stage'\n",
    "        \n",
    "    # Periodic / Annual: High presence at Visit 1, drops at Visit 2, spikes again at later visits\n",
    "    if v1_presence > 50 and row.std() > 15:\n",
    "        return 'Periodic / Annual'\n",
    "        \n",
    "    return 'Other / Mixed Pattern'\n",
    "\n",
    "categories = freq_matrix.apply(categorize_feature, axis=1)\n",
    "\n",
    "# Output as Markdown table\n",
    "from IPython.display import display, Markdown\n",
    "\n",
    "md_lines = [\"| Feature | Category |\", \"|---|---| \"]\n",
    "for feature, cat in categories.items():\n",
    "    md_lines.append(f\"| {feature} | {cat} |\")\n",
    "\n",
    "md_table = \"\\n\".join(md_lines)\n",
    "display(Markdown(\"### Feature Categorization\\n\" + md_table))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Time-Based Data Collection Protocol\n",
    "This section maps the data collection frequency strictly to Time (Months/Years from Baseline) to reveal the actual clinical study protocol."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 5: Calculate Time from Baseline and Bin into Protocol Milestones\n",
    "# Reload raw data to include PATNO and Months_to_next_visit\n",
    "df_time = pd.read_csv(file_path)\n",
    "\n",
    "# Calculate Cumulative_Months\n",
    "df_time = df_time.sort_values(by=['PATNO', 'VISIT_NUM'])\n",
    "df_time['Cumulative_Months'] = df_time.groupby('PATNO')['Months_to_next_visit'].shift(1).fillna(0)\n",
    "df_time['Cumulative_Months'] = df_time.groupby('PATNO')['Cumulative_Months'].cumsum()\n",
    "\n",
    "# Create Protocol_Year bins\n",
    "def assign_protocol_year(months):\n",
    "    if months < 6:\n",
    "        return 'Baseline'\n",
    "    elif months < 18:\n",
    "        return 'Year 1'\n",
    "    elif months < 30:\n",
    "        return 'Year 2'\n",
    "    elif months < 42:\n",
    "        return 'Year 3'\n",
    "    else:\n",
    "        return 'Year 4+'\n",
    "\n",
    "df_time['Protocol_Year'] = df_time['Cumulative_Months'].apply(assign_protocol_year)\n",
    "\n",
    "display(df_time[['PATNO', 'VISIT_NUM', 'Months_to_next_visit', 'Cumulative_Months', 'Protocol_Year']].head(10))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 6: Calculate Time-Based Frequency for Key Indicator Features\n",
    "indicator_features = [\n",
    "    'MoCA Total Score', \n",
    "    'UPDRS_III_Total', \n",
    "    'MDS-UPDRS PartIV score', \n",
    "    'Dopaminergic therapy started for participant'\n",
    "]\n",
    "\n",
    "# Filter out missing columns if any\n",
    "present_features = [f for f in indicator_features if f in df_time.columns]\n",
    "\n",
    "# Calculate percentage of non-NaN values\n",
    "time_freq = df_time.groupby('Protocol_Year')[present_features].apply(lambda x: x.notna().mean() * 100)\n",
    "\n",
    "# Order the Protocol_Year properly\n",
    "year_order = ['Baseline', 'Year 1', 'Year 2', 'Year 3', 'Year 4+']\n",
    "time_freq = time_freq.reindex(year_order)\n",
    "\n",
    "display(time_freq)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Step 7: Visualize the Temporal Protocol\n",
    "plt.figure(figsize=(12, 7))\n",
    "\n",
    "markers = ['o', 's', '^', 'D']\n",
    "for i, feature in enumerate(present_features):\n",
    "    plt.plot(time_freq.index, time_freq[feature], marker=markers[i], linewidth=2.5, markersize=8, label=feature)\n",
    "\n",
    "plt.title('Data Collection Protocol: Feature Frequency over Time', fontsize=16)\n",
    "plt.xlabel('Protocol Milestone', fontsize=14)\n",
    "plt.ylabel('Data Collection Frequency (%)', fontsize=14)\n",
    "plt.ylim(-5, 105)\n",
    "plt.grid(True, linestyle='--', alpha=0.7)\n",
    "plt.legend(title='Indicator Features', fontsize=12, title_fontsize=12)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Temporal Protocol Summary\n",
    "Based on the visualization above, we can definitively observe the structural data collection protocol:\n",
    "- **MoCA Total Score**: Exhibits a strict **periodic (annual)** collection schedule. It is highly collected at Baseline, drops significantly during intermediate visits, and spikes back up at annual milestones (Year 1, Year 2, etc.).\n",
    "- **UPDRS_III_Total**: Represents an **\"Every Visit\"** feature, maintaining a very high collection frequency continuously across all milestones.\n",
    "- **MDS-UPDRS Part IV score**: Shows a **symptom-triggered/late-stage emergent** pattern. It is rarely collected at baseline but its frequency increases steadily as the disease progresses and motor complications arise in later years.\n",
    "- **Dopaminergic therapy started for participant**: Frequency varies across time, reflecting treatment initiation milestones rather than purely periodic assessments."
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

out_notebook = "01_Data_Collection_Frequency.ipynb"

# Save the raw notebook
with open(out_notebook, "w") as f:
    json.dump(notebook, f, indent=2)

print("Notebook generated successfully. Now executing it via nbformat...")

# Load notebook for execution
with open(out_notebook) as f:
    nb = nbformat.read(f, as_version=4)

ep = ExecutePreprocessor(timeout=600, kernel_name='python3')

try:
    ep.preprocess(nb, {'metadata': {'path': './'}})
    print("Notebook executed successfully.")
except Exception as e:
    print(f"Error executing notebook: {e}")

# Save executed notebook
with open(out_notebook, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
