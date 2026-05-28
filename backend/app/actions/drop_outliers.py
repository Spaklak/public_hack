from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.actions.base import ActionResult, bad_request, make_new_version, require_columns
from app.state import DatasetState


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _resolve_columns(state: DatasetState, columns_param: Any) -> list[str]:
    df = state.df
    if columns_param == "all" or columns_param is None:
        ignore = set(state.ignore_columns or [])
        return [
            c for c in df.columns
            if c != state.label_column and c not in ignore and _is_numeric(df[c])
        ]
    if isinstance(columns_param, list) and columns_param:
        cols = [str(c) for c in columns_param]
        require_columns(state, cols)
        non_numeric = [c for c in cols if not _is_numeric(df[c])]
        if non_numeric:
            bad_request(f"non-numeric columns: {non_numeric}")
        return cols
    bad_request("'columns' must be a non-empty list or 'all'")
    return []  # for type checker


def apply(state: DatasetState, params: dict[str, Any]) -> ActionResult:
    """IQR-based outlier removal — drops rows where any selected numeric column
    has a value outside [Q1 − k·IQR, Q3 + k·IQR].

    Params:
      columns: list[str] | "all" — numeric columns to use as outlier criteria
                                   (default: all numeric, excl. label and ignored).
      k:       float (default 1.5) — IQR multiplier (Tukey's fence).
    """
    try:
        k = float(params.get("k", 1.5))
    except (TypeError, ValueError):
        bad_request("'k' must be a number")
        return  # type checker
    if k <= 0:
        bad_request("'k' must be > 0")

    cols = _resolve_columns(state, params.get("columns"))
    if not cols:
        bad_request("no numeric columns to process")

    df_new = state.df.copy()
    audit: list[dict] = []
    frozen = (state.extras or {}).get("outlier_bounds") or {}

    mask_drop = pd.Series(False, index=df_new.index)
    for col in cols:
        s = df_new[col].dropna()
        if len(s) < 4:
            continue
        if col in frozen:
            q1 = float(frozen[col]["q1"])
            q3 = float(frozen[col]["q3"])
            source = "frozen"
        else:
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            source = "current"
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr <= 0:
            continue
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        col_mask = df_new[col].notna() & ((df_new[col] < lower) | (df_new[col] > upper))
        n_marked = int(col_mask.sum())
        if n_marked == 0:
            continue
        audit.append({
            "column": col,
            "n_marked": n_marked,
            "lower": round(lower, 4),
            "upper": round(upper, 4),
            "bounds_source": source,
        })
        mask_drop = mask_drop | col_mask

    total_dropped = int(mask_drop.sum())
    if total_dropped == 0:
        bad_request(f"no outliers found beyond IQR k={k}")
    if total_dropped == len(df_new):
        bad_request("all rows would be dropped — refusing to wipe dataset")
    df_new = df_new.loc[~mask_drop].reset_index(drop=True)

    new_state = make_new_version(
        state,
        df_new,
        action_name="drop_outliers",
        params={"columns": cols, "k": k},
        extra_log={"audit": audit, "rows_dropped": total_dropped},
    )
    return ActionResult(
        new_state=new_state,
        warnings=[],
        extra_log={"columns_processed": len(audit), "rows_dropped": total_dropped},
    )
