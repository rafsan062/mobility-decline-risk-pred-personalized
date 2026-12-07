"""
Leakage-safe preprocessing for PD fall-risk modeling.

Imputation fallbacks (median/mode) and sentinel medians are fit on training
patients only, then applied to val/test. Within-patient forward-fill is safe
because it never uses another patient's values or future visits.

Also excludes Months_to_next_visit from model features (unknown at prediction time).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "Falls in next 12 months"

# Meta / leakage columns — never used as predictors
EXCLUDE_COLS = {
    "PATNO",
    "EVENT_ID",
    "VISIT_NUM",
    "TOTAL_VISITS",
    TARGET_COL,
    "Months_to_next_visit",  # known only after the next visit occurs
}

TIER1 = {
    "DOPTHERST": "Dopaminergic therapy started for participant",
    "NP4TOT": "MDS-UPDRS PartIV score",
    "MCATOT": "MoCA Total Score",
}

TIER2_COLS = [
    "BMI",
    "UPDRS_III_Total",
    "Total Depression Score",
    "Able to get on and off toilet",
    "Able to step up and down curbs",
    "Able to get in and out of a car",
    "Able to get out of bed into chair",
    "Able to run errands and shop",
    "Able to get off floor without help",
    "Able to go for a walk of at least 15 min",
    "able_weighted_score",
    "lightheaded after standing",
    "fainted",
    "Postural_hypotension",
    "MDS-UPDRS Part I Score",
    "Daytime_Sleepiness",
    "Urinary_Problems",
    "Gait",
    "Postural_Stability",
    "Hoehn_And_Yahr_Stage",
    # UPDRS Part II (added for personalization-eval pipeline)
    "UPDRS_II_Total",
    "UPDRS_II_Walk",
    "UPDRS_II_Freeze",
    "UPDRS_II_Rise",
    "UPDRS_II_Turn",
]

STATIC_COLS = [
    "SEX",
    "RACE",
    "Resting Tremor present at diagnosis?",
    "Rigidity present at diagnosis?",
    "Bradykinesia present at diagnosis?",
    "Side predominantly affected at onset",
    "Postural instability present at dx?",
    "FamilyHistory",
]

NEURO_QOL_DROPS = [
    "Able to get on and off toilet",
    "Able to step up and down curbs",
    "Able to get in and out of a car",
    "Able to get out of bed into chair",
    "Able to run errands and shop",
    "Able to get off floor without help",
    "Able to go for a walk of at least 15 min",
]

SENTINEL_COLS = ["Gait", "Postural_Stability", "Hoehn_And_Yahr_Stage"]

DELTA_COLS = {
    "UPDRS_III_Total": "UPDRS_III_Delta",
    "MoCA Total Score": "MoCA_Delta",
    "Hoehn_And_Yahr_Stage": "HY_Delta",
    "able_weighted_score": "Mobility_Delta",
}

BASELINE_DELTA_COLS = {
    "UPDRS_III_Total": "UPDRS_III_Baseline_Delta",
    "MoCA Total Score": "MoCA_Baseline_Delta",
}

SEED = 42


def load_raw_v3(path: str = "../data/Longitudinal_Final_Data_V3.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True)


def split_patients(
    df: pd.DataFrame,
    with_val: bool = False,
    test_size: float = 0.20,
    val_size_of_remainder: float = 0.25,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, ...]:
    """
    Patient-level split. Single-visit patients always go to training
    (they cannot be scored on row-2+ evaluation).

    If with_val=False: returns (train_df, test_df)
    If with_val=True:  returns (train_df, val_df, test_df)
      (~60% / 20% / 20% of multi-visit patients)
    """
    visit_counts = df.groupby("PATNO").size()
    single_visit = visit_counts[visit_counts == 1].index.tolist()
    multi_visit = visit_counts[visit_counts > 1].index.tolist()
    max_fall = df[df["PATNO"].isin(multi_visit)].groupby("PATNO")[TARGET_COL].max()

    train_val_multi, test_multi = train_test_split(
        max_fall.index.tolist(),
        test_size=test_size,
        random_state=seed,
        stratify=max_fall.values,
    )

    if not with_val:
        train_patnos = single_visit + train_val_multi
        test_patnos = test_multi
        train_df = df[df["PATNO"].isin(train_patnos)].copy().sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True)
        test_df = df[df["PATNO"].isin(test_patnos)].copy().sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True)
        return train_df, test_df

    train_val_max_fall = max_fall.loc[train_val_multi]
    train_multi, val_multi = train_test_split(
        train_val_multi,
        test_size=val_size_of_remainder,
        random_state=seed,
        stratify=train_val_max_fall.values,
    )
    train_patnos = single_visit + list(train_multi)
    val_patnos = list(val_multi)
    test_patnos = list(test_multi)

    train_df = df[df["PATNO"].isin(train_patnos)].copy().sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True)
    val_df = df[df["PATNO"].isin(val_patnos)].copy().sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True)
    test_df = df[df["PATNO"].isin(test_patnos)].copy().sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True)
    return train_df, val_df, test_df


def _mode_or_zero(series: pd.Series):
    non_null = series.dropna()
    if non_null.empty:
        return 0.0
    modes = non_null.mode()
    return modes.iloc[0] if len(modes) else 0.0


def _median_or_zero(series: pd.Series) -> float:
    non_null = series.dropna()
    if non_null.empty:
        return 0.0
    return float(non_null.median())


def fit_imputation_stats(train_df: pd.DataFrame) -> Dict:
    """
    Fit fallback fill values on training rows only.
    Within-patient ffill is applied first when estimating residuals for continuous cols.
    """
    df = train_df.sort_values(["PATNO", "VISIT_NUM"]).copy()
    stats: Dict = {"tier2_fills": {}, "static_fills": {}, "moca_median": None}

    # MoCA: after patient ffill, residual median from train
    moca_col = TIER1["MCATOT"]
    if moca_col in df.columns:
        moca_ff = df.groupby("PATNO")[moca_col].ffill()
        stats["moca_median"] = _median_or_zero(moca_ff)

    for col in TIER2_COLS:
        if col not in df.columns:
            continue
        s_ff = df.groupby("PATNO")[col].ffill()
        if s_ff.nunique(dropna=True) > 10:
            stats["tier2_fills"][col] = ("median", _median_or_zero(s_ff))
        else:
            stats["tier2_fills"][col] = ("mode", _mode_or_zero(s_ff))

    for col in STATIC_COLS:
        if col not in df.columns:
            continue
        stats["static_fills"][col] = _mode_or_zero(df[col])

    return stats


def apply_imputation(df: pd.DataFrame, stats: Dict) -> pd.DataFrame:
    """Apply the same three-tier strategy as notebook 02, using frozen train stats."""
    out = df.sort_values(["PATNO", "VISIT_NUM"]).copy()

    # Tier 1: missingness indicators + structural zeros / MoCA
    for short_name, col in TIER1.items():
        if col in out.columns:
            out[f"{short_name}_isna"] = out[col].isna().astype(float)

    if TIER1["DOPTHERST"] in out.columns:
        out[TIER1["DOPTHERST"]] = out[TIER1["DOPTHERST"]].fillna(0.0)
    if TIER1["NP4TOT"] in out.columns:
        out[TIER1["NP4TOT"]] = out[TIER1["NP4TOT"]].fillna(0.0)

    moca_col = TIER1["MCATOT"]
    if moca_col in out.columns:
        out[moca_col] = out.groupby("PATNO")[moca_col].ffill()
        out[moca_col] = out[moca_col].fillna(stats["moca_median"])

    # Tier 2: patient ffill then train fallback
    for col, (kind, fill_val) in stats["tier2_fills"].items():
        if col not in out.columns:
            continue
        out[col] = out.groupby("PATNO")[col].ffill()
        out[col] = out[col].fillna(fill_val)

    # Tier 3: static demographics
    for col, fill_val in stats["static_fills"].items():
        if col in out.columns:
            out[col] = out[col].fillna(fill_val)

    return out.reset_index(drop=True)


def fit_sentinel_medians(train_df: pd.DataFrame) -> Dict[str, float]:
    """After replacing 101 -> NaN and patient ffill, take train medians."""
    medians = {}
    df = train_df.copy()
    for col in SENTINEL_COLS:
        if col not in df.columns:
            continue
        s = df[col].replace(101.0, np.nan)
        s = s.groupby(df["PATNO"]).ffill()
        medians[col] = _median_or_zero(s)
    return medians


def engineer_features(df: pd.DataFrame, sentinel_medians: Dict[str, float]) -> pd.DataFrame:
    """Sentinel cleaning, Neuro-QoL drop, temporal + baseline deltas (notebook 03)."""
    out = df.sort_values(["PATNO", "VISIT_NUM"]).copy()

    for col in SENTINEL_COLS:
        if col not in out.columns:
            continue
        out[col + "_unable"] = (out[col] == 101.0).astype(float)
        out[col] = out[col].replace(101.0, np.nan)
        out[col] = out.groupby("PATNO")[col].ffill()
        out[col] = out[col].fillna(sentinel_medians.get(col, 0.0))

    drop_present = [c for c in NEURO_QOL_DROPS if c in out.columns]
    out = out.drop(columns=drop_present)

    for col, new_col in DELTA_COLS.items():
        if col in out.columns:
            out[new_col] = out.groupby("PATNO")[col].diff()

    for col, new_col in BASELINE_DELTA_COLS.items():
        if col in out.columns:
            out[new_col] = out[col] - out.groupby("PATNO")[col].transform("first")

    delta_features = [c for c in list(DELTA_COLS.values()) + list(BASELINE_DELTA_COLS.values()) if c in out.columns]
    if delta_features:
        out[delta_features] = out[delta_features].fillna(0.0)

    return out.reset_index(drop=True)


def prepare_splits(
    raw_df: pd.DataFrame,
    with_val: bool = False,
    seed: int = SEED,
) -> Dict:
    """
    Full leakage-safe pipeline:
      split patients -> fit impute/sentinel on train -> transform all -> engineer.

    Returns dict with dataframes and fit artifacts.
    """
    if with_val:
        train_raw, val_raw, test_raw = split_patients(raw_df, with_val=True, seed=seed)
        imp_stats = fit_imputation_stats(train_raw)
        train_imp = apply_imputation(train_raw, imp_stats)
        val_imp = apply_imputation(val_raw, imp_stats)
        test_imp = apply_imputation(test_raw, imp_stats)

        sent_med = fit_sentinel_medians(train_imp)
        train_df = engineer_features(train_imp, sent_med)
        val_df = engineer_features(val_imp, sent_med)
        test_df = engineer_features(test_imp, sent_med)

        return {
            "train_df": train_df,
            "val_df": val_df,
            "test_df": test_df,
            "imp_stats": imp_stats,
            "sentinel_medians": sent_med,
        }

    train_raw, test_raw = split_patients(raw_df, with_val=False, seed=seed)
    imp_stats = fit_imputation_stats(train_raw)
    train_imp = apply_imputation(train_raw, imp_stats)
    test_imp = apply_imputation(test_raw, imp_stats)

    sent_med = fit_sentinel_medians(train_imp)
    train_df = engineer_features(train_imp, sent_med)
    test_df = engineer_features(test_imp, sent_med)

    return {
        "train_df": train_df,
        "test_df": test_df,
        "imp_stats": imp_stats,
        "sentinel_medians": sent_med,
    }


def prepare_final_train_val(
    raw_df: pd.DataFrame,
    train_patnos: Sequence,
    val_patnos: Sequence,
    test_patnos: Sequence,
) -> Dict:
    """
    After HPO: refit imputation on train+val (still excluding test), then engineer.
    Used so the final personalized model sees the full non-test training budget.
    """
    fit_raw = raw_df[raw_df["PATNO"].isin(list(train_patnos) + list(val_patnos))].copy()
    test_raw = raw_df[raw_df["PATNO"].isin(list(test_patnos))].copy()

    imp_stats = fit_imputation_stats(fit_raw)
    fit_imp = apply_imputation(fit_raw, imp_stats)
    test_imp = apply_imputation(test_raw, imp_stats)

    sent_med = fit_sentinel_medians(fit_imp)
    fit_df = engineer_features(fit_imp, sent_med)
    test_df = engineer_features(test_imp, sent_med)

    return {
        "fit_df": fit_df.sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True),
        "test_df": test_df.sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True),
        "imp_stats": imp_stats,
        "sentinel_medians": sent_med,
    }


def feature_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in EXCLUDE_COLS]


def build_preprocessor(train_df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> Tuple[ColumnTransformer, List[str], List[str], List[str]]:
    cols = feature_cols if feature_cols is not None else feature_columns(train_df)
    cat_cols = [c for c in cols if not is_numeric_dtype(train_df[c])]
    num_cols = [c for c in cols if c not in cat_cols]
    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    return preprocessor, cols, num_cols, cat_cols


def print_split_summary(splits: Dict, with_val: bool = False) -> None:
    train_df = splits["train_df"] if "train_df" in splits else splits["fit_df"]
    test_df = splits["test_df"]
    print(f"Train: {len(train_df)} rows, {train_df['PATNO'].nunique()} patients")
    if with_val and "val_df" in splits:
        val_df = splits["val_df"]
        print(f"Val  : {len(val_df)} rows, {val_df['PATNO'].nunique()} patients")
    print(f"Test : {len(test_df)} rows, {test_df['PATNO'].nunique()} patients")
    print(f"Excluded from features: {sorted(EXCLUDE_COLS)}")
    feats = feature_columns(train_df)
    print(f"Feature count: {len(feats)}")
    assert "Months_to_next_visit" not in feats


# ---------------------------------------------------------------------------
# Part II merge + short-history features (personalization-eval pipeline)
# ---------------------------------------------------------------------------

PART2_RENAME = {
    "NP2PTOT": "UPDRS_II_Total",
    "NP2WALK": "UPDRS_II_Walk",
    "NP2FREZ": "UPDRS_II_Freeze",
    "NP2RISE": "UPDRS_II_Rise",
    "NP2TURN": "UPDRS_II_Turn",
}


def merge_updrs_part2(
    df: pd.DataFrame,
    part2_path: str,
) -> pd.DataFrame:
    """Left-merge selected MDS-UPDRS Part II items onto visit rows."""
    p2 = pd.read_csv(part2_path, low_memory=False)
    keep = ["PATNO", "EVENT_ID"] + [c for c in PART2_RENAME if c in p2.columns]
    p2 = p2[keep].drop_duplicates(["PATNO", "EVENT_ID"], keep="first")
    p2 = p2.rename(columns=PART2_RENAME)
    out = df.merge(p2, on=["PATNO", "EVENT_ID"], how="left")
    return out


HISTORY_BASE_COLS = [
    "UPDRS_III_Total",
    "Gait",
    "Postural_Stability",
    "Hoehn_And_Yahr_Stage",
    "able_weighted_score",
    "MoCA Total Score",
    "Falls in past 12 months",
    "Freezing of gait in past 12 months",
    "UPDRS_II_Total",
    "UPDRS_II_Walk",
    "UPDRS_II_Freeze",
]


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add previous-visit features and previous label (shifted target).
    Safe for personalization tests: uses only past within patient.
    """
    out = df.sort_values(["PATNO", "VISIT_NUM"]).copy()
    # previous realized fall outcome (label of prior row) — available after that visit
    out["prev_fall_label"] = out.groupby("PATNO")[TARGET_COL].shift(1)
    for col in HISTORY_BASE_COLS:
        if col not in out.columns:
            continue
        out[f"prev_{col}"] = out.groupby("PATNO")[col].shift(1)
    # first visit: fill history with 0 / current neutral
    hist_cols = [c for c in out.columns if c.startswith("prev_")]
    out[hist_cols] = out[hist_cols].fillna(0.0)
    return out.reset_index(drop=True)
