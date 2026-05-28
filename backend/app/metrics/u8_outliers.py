from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.preprocess import classify_columns
from app.state import DatasetState


DEFAULT_IQR_K = 1.5
TOP_OUTLIER_INDICES = 10


def _z3_count(s: pd.Series) -> int:
    if len(s) < 2:
        return 0
    mean = float(s.mean())
    std = float(s.std())
    if std == 0 or not np.isfinite(std):
        return 0
    return int(((s - mean).abs() / std > 3).sum())


def compute_frozen_quartiles(df: pd.DataFrame, ignore: list[str] | None = None) -> dict[str, dict]:
    """Quartiles per numeric column on the *original* distribution.
    Stored once in state.extras["outlier_bounds"] and reused on later versions,
    so removing outliers doesn't shrink the IQR and surface new ones."""
    typed = classify_columns(df, ignore=list(ignore or []))
    out: dict[str, dict] = {}
    for col in typed.numeric:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        if not np.isfinite(q1) or not np.isfinite(q3):
            continue
        out[col] = {"q1": q1, "q3": q3}
    return out


def _resolve_quartiles(state: DatasetState, col: str, series: pd.Series) -> tuple[float, float, bool]:
    """Returns (q1, q3, frozen). Uses state.extras["outlier_bounds"] if present,
    otherwise computes from the current series."""
    frozen = (state.extras or {}).get("outlier_bounds") or {}
    if col in frozen:
        return float(frozen[col]["q1"]), float(frozen[col]["q3"]), True
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    return q1, q3, False


def compute(state: DatasetState, k: float = DEFAULT_IQR_K) -> dict:
    """Per-column IQR-based outlier diagnostics.

    For each numeric column (excluding label and ignored), compute:
      q1, q3, iqr, lower_bound, upper_bound,
      n_low, n_high, n_total, pct,
      z3_count (cross-reference with z-score > 3),
      min/max value among outliers,
      example row indices.

    Returns also rows_with_any_outlier — union of outlier rows across columns.
    """
    df = state.df
    ignore = list(state.ignore_columns or [])
    if state.label_column and state.label_column not in ignore:
        ignore = [*ignore, state.label_column]
    classified = classify_columns(df, ignore=ignore)
    numeric_cols = list(classified.numeric)

    cols: dict[str, dict] = {}
    total_outlier_rows: set[int] = set()
    frozen_used = False

    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1, q3, is_frozen = _resolve_quartiles(state, col, s)
        if is_frozen:
            frozen_used = True
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr <= 0:
            cols[col] = {
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": 0.0,
                "lower_bound": round(q1, 4),
                "upper_bound": round(q3, 4),
                "n_low": 0,
                "n_high": 0,
                "n_total": 0,
                "pct": 0.0,
                "z3_count": _z3_count(s),
                "min_outlier": None,
                "max_outlier": None,
                "examples": [],
                "flat": True,
            }
            continue

        lower = q1 - k * iqr
        upper = q3 + k * iqr

        col_series = df[col]
        not_na = col_series.notna()
        low_mask = not_na & (col_series < lower)
        high_mask = not_na & (col_series > upper)
        mask = low_mask | high_mask

        n_low = int(low_mask.sum())
        n_high = int(high_mask.sum())
        n_total = n_low + n_high

        outlier_idx = np.where(mask.to_numpy())[0]
        examples = outlier_idx[:TOP_OUTLIER_INDICES].astype(int).tolist()

        if n_total > 0:
            vals = col_series[mask].to_numpy(dtype=float)
            min_out = float(np.nanmin(vals))
            max_out = float(np.nanmax(vals))
        else:
            min_out = None
            max_out = None

        cols[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "n_low": n_low,
            "n_high": n_high,
            "n_total": n_total,
            "pct": round(n_total / max(len(df), 1), 4),
            "z3_count": _z3_count(s),
            "min_outlier": round(min_out, 4) if min_out is not None else None,
            "max_outlier": round(max_out, 4) if max_out is not None else None,
            "examples": examples,
            "flat": False,
            "frozen": is_frozen,
        }
        total_outlier_rows.update(outlier_idx.tolist())

    return {
        "method": "iqr",
        "k": k,
        "n_numeric": len(numeric_cols),
        "n_columns_analyzed": len(cols),
        "columns": cols,
        "rows_with_any_outlier": len(total_outlier_rows),
        "rows_with_any_outlier_pct": round(len(total_outlier_rows) / max(len(df), 1), 4),
        "n_rows": int(len(df)),
        "frozen_bounds": frozen_used,
    }
