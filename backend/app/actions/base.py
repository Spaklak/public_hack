from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import HTTPException

from app.config import STORAGE_DIR
from app.core.io_utils import save_parquet
from app.state import STORE, DatasetState


@dataclass
class ActionResult:
    new_state: DatasetState
    warnings: list[str]
    extra_log: dict[str, Any]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_new_version(
    parent: DatasetState,
    df_new: pd.DataFrame,
    *,
    action_name: str,
    params: dict[str, Any],
    ignore_overrides: list[str] | None = None,
    label_override: str | None = None,
    extra_log: dict[str, Any] | None = None,
) -> DatasetState:
    """Create a new DatasetState as a child of `parent`.

    - df_new — already-mutated DataFrame (or shallow copy if no row/col change).
    - Persists parquet snapshot on disk.
    - Carries over detected_mode, label_column, prob_columns, pred_column,
      target_distribution, task_type and reliability data.
    - ignore_columns: if `ignore_overrides` is provided, it replaces the list;
      otherwise it's inherited as-is, but pruned to columns that still exist.
    - Logs the action in `action_log`.
    - Does NOT recompute metrics — caller is responsible (usually pipeline.run_full).
    """
    new_vid = uuid.uuid4().hex
    parquet_path = str(STORAGE_DIR / f"{new_vid}.parquet")
    save_parquet(df_new, parquet_path)

    inherited_ignore = ignore_overrides if ignore_overrides is not None else list(parent.ignore_columns)
    existing_cols = set(df_new.columns)
    cleaned_ignore = [c for c in inherited_ignore if c in existing_cols]

    label_col = label_override if label_override is not None else parent.label_column
    if label_col and label_col not in existing_cols:
        label_col = None

    file_meta = dict(parent.file_meta or {})
    file_meta["created_at"] = _now_iso()
    file_meta["origin_version_id"] = parent.file_meta.get("origin_version_id", parent.version_id)

    log_entry = {
        "version_id": new_vid,
        "parent_version_id": parent.version_id,
        "action_name": action_name,
        "params": params,
        "performed_at": _now_iso(),
    }
    if extra_log:
        log_entry.update(extra_log)

    inherited_extras: dict[str, Any] = {}
    parent_bounds = (parent.extras or {}).get("outlier_bounds")
    if parent_bounds:
        inherited_extras["outlier_bounds"] = {
            c: v for c, v in parent_bounds.items() if c in existing_cols
        }

    new_state = DatasetState(
        version_id=new_vid,
        df=df_new,
        parquet_path=parquet_path,
        file_meta=file_meta,
        detected_mode=parent.detected_mode,
        label_column=label_col,
        pred_column=parent.pred_column if parent.pred_column in existing_cols else None,
        prob_columns=[c for c in parent.prob_columns if c in existing_cols],
        ignore_columns=cleaned_ignore,
        target_distribution=parent.target_distribution,
        task_type=parent.task_type,
        metrics={},
        extras=inherited_extras,
        parent_version_id=parent.version_id,
        action_name=action_name,
        action_params=params,
        action_log=[*parent.action_log, log_entry],
    )
    STORE[new_vid] = new_state
    return new_state


def bad_request(msg: str) -> None:
    raise HTTPException(status_code=400, detail=msg)


def require_label(state: DatasetState) -> str:
    if not state.label_column or state.label_column not in state.df.columns:
        raise HTTPException(status_code=409, detail="action requires a label_column to be configured")
    return state.label_column


def require_columns(state: DatasetState, cols: list[str]) -> None:
    missing = [c for c in cols if c not in state.df.columns]
    if missing:
        bad_request(f"unknown columns: {missing}")
