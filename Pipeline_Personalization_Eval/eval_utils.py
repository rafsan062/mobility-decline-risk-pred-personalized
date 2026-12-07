"""Shared metrics, threshold tuning, and result I/O for the personalization-eval pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DATA_DIR = Path(__file__).resolve().parent / "data"
TARGET_COL = "Falls in next 12 months"
PAST_FALLS_COL = "Falls in past 12 months"


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def row2plus_mask(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask: True for visit index >= 1 within each patient (row 2+)."""
    df = df.sort_values(["PATNO", "VISIT_NUM"])
    rank = df.groupby("PATNO").cumcount()
    return (rank.values >= 1)


def filter_row2plus(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["PATNO", "VISIT_NUM"]).reset_index(drop=True)
    return df.groupby("PATNO", group_keys=False).apply(lambda g: g.iloc[1:]).reset_index(drop=True)


def classification_metrics(y_true, y_pred, y_score=None) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1], zero_division=0
    )
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "fall_precision": float(p[1]),
        "fall_recall": float(r[1]),
        "fall_f1": float(f[1]),
        "nofall_precision": float(p[0]),
        "nofall_recall": float(r[0]),
        "nofall_f1": float(f[0]),
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        y_score = np.asarray(y_score, dtype=float)
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def tune_threshold_for_recall(
    y_true,
    y_score,
    min_precision: float = 0.35,
    grid: Optional[Sequence[float]] = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Pick probability threshold on a validation set to maximize Fall recall
    subject to Fall precision >= min_precision. Falls back to best Fall F1
    if no threshold meets the precision floor.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if grid is None:
        grid = np.unique(np.concatenate([
            np.linspace(0.05, 0.95, 37),
            np.quantile(y_score, np.linspace(0.05, 0.95, 19)),
        ]))

    feasible = []
    all_rows = []
    for t in grid:
        pred = (y_score >= t).astype(int)
        m = classification_metrics(y_true, pred, y_score)
        m["threshold"] = float(t)
        all_rows.append(m)
        if m["fall_precision"] + 1e-12 >= min_precision:
            feasible.append(m)

    if feasible:
        best = max(feasible, key=lambda d: (d["fall_recall"], d["fall_f1"], -d["threshold"]))
    else:
        best = max(all_rows, key=lambda d: (d["fall_f1"], d["fall_recall"]))
    return float(best["threshold"]), best


def metrics_at_threshold(y_true, y_score, threshold: float) -> Dict[str, float]:
    pred = (np.asarray(y_score) >= threshold).astype(int)
    m = classification_metrics(y_true, pred, y_score)
    m["threshold"] = float(threshold)
    return m


def subgroup_masks(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Subgroups on a row-2+ frame using past falls at the current visit."""
    past = df[PAST_FALLS_COL].fillna(0).astype(float).values
    return {
        "all": np.ones(len(df), dtype=bool),
        "no_prior_falls": past < 1,
        "prior_falls": past >= 1,
    }


def save_result_row(path: Path, row: Dict) -> None:
    ensure_dirs()
    path = Path(path)
    df_new = pd.DataFrame([row])
    if path.exists():
        df_old = pd.read_csv(path)
        # replace same model+variant+subgroup+threshold_mode if present
        keys = [k for k in ["model", "variant", "subgroup", "threshold_mode"] if k in df_new.columns and k in df_old.columns]
        if keys:
            mask = np.ones(len(df_old), dtype=bool)
            for k in keys:
                mask &= df_old[k].astype(str).values == str(df_new.iloc[0][k])
            df_old = df_old.loc[~mask]
            df = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(path, index=False)


def save_predictions(path: Path, df: pd.DataFrame) -> None:
    ensure_dirs()
    df.to_csv(path, index=False)


def load_all_results(pattern: str = "metrics_*.csv") -> pd.DataFrame:
    ensure_dirs()
    files = sorted(RESULTS_DIR.glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def naive_past_falls_scores(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Heuristic: predict fall if past falls >= 1; score = clipped past/2."""
    past = df[PAST_FALLS_COL].fillna(0).astype(float).values
    pred = (past >= 1).astype(int)
    score = np.clip(past / 2.0, 0, 1)
    return pred, score
