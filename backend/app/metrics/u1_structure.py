from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.core.preprocess import classify_columns
from app.state import DatasetState


def _column_role(col: str, label: str | None, ignore: list[str], typing) -> str:
    if label and col == label:
        return "target"
    if col in ignore:
        return "ignored"
    if col in typing.numeric:
        return "numeric"
    if col in typing.categorical:
        return "categorical"
    if col in typing.bool_:
        return "bool"
    if col in typing.text:
        return "text"
    return "other"


def compute(state: DatasetState) -> dict:
    df = state.df
    label = state.label_column
    ignore = state.ignore_columns or []

    typing = classify_columns(df, ignore=[*ignore, *( [label] if label else [] )])

    classes: list[str] | None = None
    n_classes: int | None = None
    task_type = state.task_type or "classification"

    if label and label in df.columns:
        series = df[label]
        nu = series.nunique(dropna=True)
        if pd.api.types.is_numeric_dtype(series) and nu > max(20, len(df) * 0.02):
            task_type = "regression"
            classes = None
            n_classes = None
        else:
            task_type = "classification"
            uniq = series.dropna().astype(str).unique().tolist()
            uniq.sort()
            classes = uniq
            n_classes = len(classes)
    elif label is None:
        task_type = "none"

    columns_info = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            dtype = "numeric"
        elif pd.api.types.is_bool_dtype(s):
            dtype = "bool"
        elif pd.api.types.is_datetime64_any_dtype(s):
            dtype = "datetime"
        else:
            dtype = "object"
        role = _column_role(col, label, ignore, typing)
        columns_info.append({"name": col, "dtype": dtype, "role": role})

    memory_mb = float(df.memory_usage(deep=True).sum()) / (1024 * 1024)

    return {
        "file": state.file_meta,
        "n_rows": int(len(df)),
        "n_features": int(len(df.columns) - (1 if label else 0) - len(ignore)),
        "n_columns_total": int(len(df.columns)),
        "columns": columns_info,
        "n_numeric": len(typing.numeric),
        "n_categorical": len(typing.categorical),
        "n_bool": len(typing.bool_),
        "n_text": len(typing.text),
        "task_type": task_type,
        "label_column": label,
        "classes": classes,
        "n_classes": n_classes,
        "detected_mode": state.detected_mode,
        "memory_mb": round(memory_mb, 3),
        "ignore_columns": ignore,
    }
