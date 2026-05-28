from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from app.core.preprocess import classify_columns
from app.state import DatasetState


MULTICOL_THRESHOLD = 0.9
WEAK_THRESHOLD = 0.05
LEAKAGE_THRESHOLD = 0.95


def _eta_squared(values: pd.Series, labels: pd.Series) -> float:
    df = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"), "y": labels}).dropna()
    if df.empty:
        return 0.0
    grand = df["v"].mean()
    ss_total = float(((df["v"] - grand) ** 2).sum())
    if ss_total == 0:
        return 0.0
    ss_between = 0.0
    for _, g in df.groupby("y"):
        if len(g) == 0:
            continue
        ss_between += len(g) * (g["v"].mean() - grand) ** 2
    return float(ss_between / ss_total)


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    df = pd.DataFrame({"a": a.astype("object"), "b": b.astype("object")}).dropna()
    if df.empty:
        return 0.0
    confusion = pd.crosstab(df["a"], df["b"])
    if confusion.shape[0] < 2 or confusion.shape[1] < 2:
        return 0.0
    n = confusion.to_numpy().sum()
    if n == 0:
        return 0.0
    try:
        chi2, _, _, _ = chi2_contingency(confusion.to_numpy(), correction=False)
    except Exception:
        return 0.0
    denom = n * (min(confusion.shape) - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(max(0.0, chi2 / denom)))


def _round_corr(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {col: {k: round(float(v), 4) for k, v in row.items()} for col, row in df.to_dict().items()}


def compute(state: DatasetState) -> dict:
    df = state.df
    typing = classify_columns(df, ignore=[*state.ignore_columns, *( [state.label_column] if state.label_column else [] )])
    numeric = typing.numeric
    categorical = typing.categorical + typing.bool_
    label = state.label_column

    pearson: dict = {}
    spearman: dict = {}
    if len(numeric) >= 2:
        num_df = df[numeric].apply(pd.to_numeric, errors="coerce")
        pearson = _round_corr(num_df.corr(method="pearson"))
        spearman = _round_corr(num_df.corr(method="spearman"))

    eta2: dict[str, float] = {}
    cramers: dict[str, float] = {}
    if label and label in df.columns:
        y = df[label]
        for col in numeric:
            eta2[col] = round(_eta_squared(df[col], y), 4)
        for col in categorical:
            cramers[col] = round(_cramers_v(df[col], y), 4)

    multicollinear_pairs: list[dict] = []
    seen: set[tuple[str, str]] = set()
    if pearson:
        for a, row in pearson.items():
            for b, v in row.items():
                if a == b:
                    continue
                key = tuple(sorted((a, b)))
                if key in seen:
                    continue
                seen.add(key)
                if abs(v) > MULTICOL_THRESHOLD:
                    multicollinear_pairs.append({"a": a, "b": b, "pearson": v})

    weak_with_label: list[str] = []
    if label:
        for col in numeric:
            corr_to_label = 0.0
            if pearson and label in pearson.get(col, {}):
                corr_to_label = abs(pearson[col][label])
            score = max(abs(eta2.get(col, 0.0)), corr_to_label)
            if score < WEAK_THRESHOLD:
                weak_with_label.append(col)
        for col in categorical:
            if cramers.get(col, 0.0) < WEAK_THRESHOLD:
                weak_with_label.append(col)

    suspicious_with_label: list[dict] = []
    if label:
        for col, v in eta2.items():
            if v > LEAKAGE_THRESHOLD:
                suspicious_with_label.append({"column": col, "measure": "eta2", "value": v})
        for col, v in cramers.items():
            if v > LEAKAGE_THRESHOLD:
                suspicious_with_label.append({"column": col, "measure": "cramers_v", "value": v})

    return {
        "pearson": pearson,
        "spearman": spearman,
        "eta_squared_with_label": eta2,
        "cramers_v_with_label": cramers,
        "flags": {
            "multicollinear_pairs": multicollinear_pairs,
            "weak_with_label": weak_with_label,
            "suspicious_with_label": suspicious_with_label,
        },
    }
