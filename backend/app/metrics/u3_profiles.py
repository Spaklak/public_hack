from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.preprocess import classify_columns
from app.state import DatasetState


def _numeric_profile(s: pd.Series) -> dict:
    arr = pd.to_numeric(s, errors="coerce").dropna().to_numpy()
    if arr.size == 0:
        return {"empty": True}
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    iqr = q3 - q1
    iqr_lo = q1 - 1.5 * iqr
    iqr_hi = q3 + 1.5 * iqr
    mean = float(arr.mean())
    std = float(arr.std(ddof=0)) or 1e-12
    z = np.abs((arr - mean) / std)
    hist, edges = np.histogram(arr, bins=30)
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr_outliers": int(((arr < iqr_lo) | (arr > iqr_hi)).sum()),
        "z3_outliers": int((z > 3).sum()),
        "histogram": {
            "counts": hist.astype(int).tolist(),
            "edges": [round(float(e), 4) for e in edges.tolist()],
        },
    }


def _categorical_profile(s: pd.Series) -> dict:
    non_null = s.dropna().astype(str)
    n = max(len(non_null), 1)
    vc = non_null.value_counts()
    top = vc.head(10)
    rare = int((vc < max(1, 0.01 * n)).sum())
    return {
        "n_unique": int(vc.shape[0]),
        "top_10": [
            {"value": str(k), "count": int(v), "pct": round(float(v) / n, 4)}
            for k, v in top.items()
        ],
        "rare_share": round(float(rare) / max(vc.shape[0], 1), 4),
    }


def _text_profile(s: pd.Series) -> dict:
    non_null = s.dropna().astype(str)
    if len(non_null) == 0:
        return {"empty": True}
    lengths = non_null.str.len().to_numpy()
    return {
        "mean_len": round(float(lengths.mean()), 2),
        "p50_len": int(np.percentile(lengths, 50)),
        "p90_len": int(np.percentile(lengths, 90)),
        "p99_len": int(np.percentile(lengths, 99)),
        "short_share": round(float((lengths < 10).mean()), 4),
    }


def compute(state: DatasetState) -> dict:
    df = state.df
    typing = classify_columns(df)

    out: dict[str, dict] = {}
    for col in typing.numeric:
        out[col] = {"type": "numeric", **_numeric_profile(df[col])}
    for col in typing.categorical:
        out[col] = {"type": "categorical", **_categorical_profile(df[col])}
    for col in typing.bool_:
        out[col] = {"type": "bool", **_categorical_profile(df[col].astype("object"))}
    for col in typing.text:
        out[col] = {"type": "text", **_text_profile(df[col])}

    return {"profiles": out}
