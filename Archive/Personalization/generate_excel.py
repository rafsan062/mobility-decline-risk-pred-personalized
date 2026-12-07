import pandas as pd

# Load raw data
df = pd.read_csv('../New_Pipeline/data/Longitudinal_Final_Data_V3.csv')

# Drop ID and Delta columns
id_cols = ['PATNO', 'EVENT_ID', 'TOTAL_VISITS', 'Months_to_next_visit', 'Falls in next 12 months']
delta_cols = [c for c in df.columns if 'delta' in c.lower()]
cols_to_analyze = [c for c in df.columns if c not in id_cols and c not in delta_cols and c != 'VISIT_NUM']

# Calculate Missing Percentage
missing_pct = (df[cols_to_analyze].isna().mean() * 100).round(2).rename('Overall Missing (%)')

# Calculate Data Collection Frequency (by VISIT_NUM)
visit_counts = df.groupby('VISIT_NUM').size()
non_nan_counts = df.groupby('VISIT_NUM')[cols_to_analyze].count()
freq_matrix = (non_nan_counts.div(visit_counts, axis=0) * 100).T.round(1)
freq_matrix.columns = [f'Visit {v} Collection Freq (%)' for v in freq_matrix.columns]

# Imputation Strategy Logic
def get_strategy(col):
    if col in ['FamilyHistory', 'Postural instability present at dx?']:
        return 'Mode Imputation'
    elif col == 'MDS-UPDRS PartIV score':
        return 'Forward-Fill -> Structural Zero (0)'
    elif col == 'Dopaminergic therapy started for participant':
        return 'Forward-Fill -> Structural Zero (0)'
    else:
        return 'Forward-Fill -> Population Median'

strategies = {col: get_strategy(col) for col in cols_to_analyze}
strat_series = pd.Series(strategies, name='Imputation Strategy')

# Combine all into one dataframe
res_df = pd.DataFrame({
    'Feature Name': cols_to_analyze,
}).set_index('Feature Name')

res_df = res_df.join(missing_pct).join(freq_matrix).join(strat_series)

# Sort by Overall Missing (%) descending
res_df = res_df.sort_values('Overall Missing (%)', ascending=False).reset_index()

res_df.to_excel('Feature_Missingness_and_Collection_Frequency.xlsx', index=False)
print("Excel file created successfully with numerical frequencies.")
