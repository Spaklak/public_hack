from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.actions.base import ActionResult, bad_request, make_new_version, require_columns
from app.state import DatasetState


NUMERIC_STRATEGIES = {"median", "mean", "zero", "value"}
CATEGORICAL_STRATEGIES = {"mode", "unknown", "value"}
ALL_STRATEGIES = NUMERIC_STRATEGIES | CATEGORICAL_STRATEGIES
# Псевдо-стратегия: автоматически выбирает median для numeric / mode для остальных.
AUTO_STRATEGY = "auto"


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _auto_strategy_for(series: pd.Series) -> str:
    """Дефолтная стратегия по типу: numeric → median, всё остальное (categorical/bool) → mode."""
    return "median" if _is_numeric(series) else "mode"


def _fill_single_column(
    series: pd.Series, strategy: str, value: Any
) -> tuple[pd.Series, int, Any]:
    """Заполняет одну колонку выбранной стратегией.

    Возвращает (filled_series, n_filled, fill_value_used). Бросает HTTPException(400)
    через `bad_request` если стратегия несовместима с типом колонки.
    """
    n_missing = int(series.isna().sum())
    if n_missing == 0:
        # ничего не заполняем — это не ошибка для bulk-режима, просто no-op
        return series, 0, None

    if _is_numeric(series):
        if strategy in {"mode", "unknown"}:
            bad_request(f"strategy '{strategy}' not applicable to numeric column")
        if strategy == "median":
            fill_value: Any = float(series.median())
        elif strategy == "mean":
            fill_value = float(series.mean())
        elif strategy == "zero":
            fill_value = 0
        else:  # value
            if value is None:
                bad_request("'value' is required for strategy='value'")
            try:
                fill_value = float(value)
            except (TypeError, ValueError):
                bad_request("'value' must be numeric for a numeric column")
    else:
        if strategy in {"median", "mean", "zero"}:
            bad_request(f"strategy '{strategy}' not applicable to non-numeric column")
        if strategy == "mode":
            mode_vals = series.dropna().mode()
            if mode_vals.empty:
                bad_request("column has no non-null values to compute mode")
            fill_value = mode_vals.iloc[0]
        elif strategy == "unknown":
            fill_value = "Unknown"
        else:  # value
            if value is None:
                bad_request("'value' is required for strategy='value'")
            fill_value = value

    if isinstance(fill_value, float) and (np.isnan(fill_value) or not np.isfinite(fill_value)):
        bad_request("computed fill value is not finite")

    filled = series.fillna(fill_value)
    return filled, n_missing, fill_value


def _resolve_target_columns(state: DatasetState, params: dict[str, Any]) -> list[str]:
    """Определяет, к каким колонкам применять fill_missing.

    Приоритет параметров:
      1. `column: str` — одна колонка (legacy).
      2. `columns: list[str]` — явный список.
      3. Если ни того, ни другого, но `strategy == "auto"` — все колонки с NaN
         (исключая label и ignore_columns).
    """
    df = state.df
    label = state.label_column
    ignore = set(state.ignore_columns or [])

    column = params.get("column")
    columns = params.get("columns")
    strategy = params.get("strategy")

    if isinstance(column, str):
        require_columns(state, [column])
        return [column]

    if isinstance(columns, list) and columns:
        cols = [str(c) for c in columns]
        require_columns(state, cols)
        return cols

    if strategy == AUTO_STRATEGY:
        # ВСЕ колонки с пропусками, кроме label и ignored
        return [
            c for c in df.columns
            if c != label and c not in ignore and int(df[c].isna().sum()) > 0
        ]

    bad_request("either 'column' (str), 'columns' (list), or strategy='auto' required")
    return []  # for type checker


def apply(state: DatasetState, params: dict[str, Any]) -> ActionResult:
    """Заполняет пропуски в одной колонке, нескольких колонках, или во всех (auto).

    Параметры (любой из вариантов):
      - column: str, strategy: ALL_STRATEGIES, value?: any                  — legacy single
      - columns: list[str], strategy: ALL_STRATEGIES | "auto", value?: any  — bulk explicit
      - strategy: "auto"                                                     — все NaN-колонки
    """
    strategy = params.get("strategy")
    value = params.get("value")

    if strategy is None:
        bad_request("'strategy' is required")
    if strategy != AUTO_STRATEGY and strategy not in ALL_STRATEGIES:
        bad_request(f"'strategy' must be 'auto' or one of {sorted(ALL_STRATEGIES)}")

    cols = _resolve_target_columns(state, params)
    if not cols:
        bad_request("no columns to fill (no missing values, or all are label/ignored)")

    df_new = state.df.copy()
    per_column_log: dict[str, dict] = {}
    total_filled = 0

    for col in cols:
        series = df_new[col]
        # При strategy='auto' каждая колонка получает свою стратегию по типу.
        effective_strategy = _auto_strategy_for(series) if strategy == AUTO_STRATEGY else strategy
        try:
            filled, n_filled, fv = _fill_single_column(series, effective_strategy, value)
        except Exception:
            # _fill_single_column бросает bad_request → HTTPException, пробрасываем
            raise
        if n_filled == 0:
            continue
        df_new[col] = filled
        per_column_log[col] = {
            "strategy": effective_strategy,
            "n_filled": n_filled,
            "fill_value": (
                float(fv) if isinstance(fv, (int, float, np.integer, np.floating)) else str(fv)
            ),
        }
        total_filled += n_filled

    if total_filled == 0:
        bad_request("no missing values were filled (all selected columns were already complete)")

    new_state = make_new_version(
        state,
        df_new,
        action_name="fill_missing",
        # Сохраняем оригинальные params для воспроизводимости в lineage.
        params={k: v for k, v in params.items() if v is not None},
        extra_log={
            "columns_filled": list(per_column_log.keys()),
            "per_column": per_column_log,
            "total_filled": total_filled,
        },
    )
    return ActionResult(
        new_state=new_state,
        warnings=[],
        extra_log={"total_filled": total_filled, "columns_processed": len(per_column_log)},
    )
