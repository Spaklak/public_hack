from __future__ import annotations

import pandas as pd

from app.config import CONSTANT_TOP_FREQ, ID_UNIQUE_RATIO, MOSTLY_MISSING_RATIO
from app.state import DatasetState


def compute(state: DatasetState) -> dict:
    df = state.df
    n = max(len(df), 1)

    # drop_column — soft-delete: колонка остаётся в df, но попадает в ignore_columns.
    # Чтобы пользователь видел, что drop сработал, исключаем ignored + label
    # из карты пропусков, suspicious-чипов и сводных счётчиков. Если потребуется
    # «архив» — можно посмотреть в lineage.
    ignore = set(state.ignore_columns or [])
    label = state.label_column
    excluded = set(ignore)
    if label:
        excluded.add(label)
    relevant_cols = [c for c in df.columns if c not in excluded]

    columns: list[dict] = []
    suspicious: dict[str, list[str]] = {"constant_like": [], "id_like": [], "mostly_missing": []}

    for col in relevant_cols:
        s = df[col]
        missing = float(s.isna().mean())
        unique = float(s.nunique(dropna=True)) / n
        if pd.api.types.is_numeric_dtype(s):
            dtype = "numeric"
        elif pd.api.types.is_bool_dtype(s):
            dtype = "bool"
        elif pd.api.types.is_datetime64_any_dtype(s):
            dtype = "datetime"
        else:
            dtype = "object"

        non_null = s.dropna()
        top_freq = 0.0
        if len(non_null) > 0:
            top_freq = float(non_null.value_counts(normalize=True).iloc[0])

        flags: list[str] = []
        if top_freq > CONSTANT_TOP_FREQ:
            flags.append("constant_like")
            suspicious["constant_like"].append(col)
        if unique > ID_UNIQUE_RATIO:
            flags.append("id_like")
            suspicious["id_like"].append(col)
        if missing > MOSTLY_MISSING_RATIO:
            flags.append("mostly_missing")
            suspicious["mostly_missing"].append(col)

        columns.append({
            "name": col,
            "dtype": dtype,
            "missing_pct": round(missing, 4),
            "unique_pct": round(unique, 4),
            "top_freq": round(top_freq, 4),
            "flags": flags,
        })

    # Счётчики строк считаем только по relevant_cols — это согласуется с тем,
    # что dropped-колонки больше не участвуют в обучении.
    if relevant_cols:
        df_rel = df[relevant_cols]
        rows_with_any_missing = int(df_rel.isna().any(axis=1).sum())
        mean_missing_per_row = float(df_rel.isna().sum(axis=1).mean())
    else:
        rows_with_any_missing = 0
        mean_missing_per_row = 0.0

    return {
        "columns": columns,
        "suspicious": suspicious,
        "rows_with_any_missing": rows_with_any_missing,
        "mean_missing_per_row": round(mean_missing_per_row, 4),
        "n_relevant_columns": len(relevant_cols),
        "n_ignored_columns": len(ignore),
    }
