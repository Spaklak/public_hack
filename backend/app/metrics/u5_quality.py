from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.preprocess import classify_columns
from app.state import DatasetState


def compute(state: DatasetState) -> dict:
    df = state.df
    n = len(df)
    if n == 0:
        return {"empty": True}

    typing = classify_columns(df, ignore=[*state.ignore_columns, *( [state.label_column] if state.label_column else [] )])
    numeric_cols = typing.numeric
    categorical_cols = typing.categorical + typing.bool_

    # Считаем missing_ratio только по «активным» колонкам (без ignore_columns и label),
    # иначе drop_column не отражается в Quality — soft-delete оставляет колонку в df.
    excluded = set(state.ignore_columns or [])
    if state.label_column:
        excluded.add(state.label_column)
    active_cols = [c for c in df.columns if c not in excluded]
    K = max(len(active_cols), 1)
    if active_cols:
        missing_ratio = df[active_cols].isna().sum(axis=1).to_numpy() / K
    else:
        missing_ratio = np.zeros(n, dtype=np.float64)
    missing_penalty = 0.4 * missing_ratio

    if numeric_cols:
        num = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        means = num.mean()
        stds = num.std(ddof=0).replace(0, 1e-12)
        z = (num - means).abs() / stds
        z_outlier_count = (z > 3).sum(axis=1).to_numpy()
        numeric_penalty = 0.3 * (z_outlier_count / max(len(numeric_cols), 1))
    else:
        numeric_penalty = np.zeros(n, dtype=np.float64)

    if categorical_cols:
        invalid_count = np.zeros(n, dtype=np.float64)
        for col in categorical_cols:
            s = df[col].astype("object")
            non_null = s.dropna()
            vc = non_null.value_counts()
            rare_values = set(vc[vc < 5].index.tolist())
            if rare_values:
                invalid_count += s.isin(rare_values).to_numpy().astype(np.float64)
        cat_penalty = 0.2 * (invalid_count / max(len(categorical_cols), 1))
    else:
        cat_penalty = np.zeros(n, dtype=np.float64)

    dup_score = state.extras.get("duplicate_score")
    if dup_score is None:
        dup_score = np.zeros(n, dtype=np.float64)
    dup_penalty = 0.1 * np.asarray(dup_score, dtype=np.float64)

    quality = 1.0 - missing_penalty - numeric_penalty - cat_penalty - dup_penalty
    quality = np.clip(quality, 0.0, 1.0)
    state.extras["quality_score"] = quality.astype(np.float32)

    hist, edges = np.histogram(quality, bins=20, range=(0.0, 1.0))
    return {
        "mean": round(float(quality.mean()), 4),
        "p10": round(float(np.percentile(quality, 10)), 4),
        "p50": round(float(np.percentile(quality, 50)), 4),
        "p90": round(float(np.percentile(quality, 90)), 4),
        "below_05": int((quality < 0.5).sum()),
        "below_03": int((quality < 0.3).sum()),
        "histogram": {
            "counts": hist.astype(int).tolist(),
            "edges": [round(float(e), 4) for e in edges.tolist()],
        },
        "components_mean": {
            "missing_penalty": round(float(missing_penalty.mean()), 4),
            "numeric_outlier_penalty": round(float(numeric_penalty.mean()), 4),
            "categorical_invalid_penalty": round(float(cat_penalty.mean()), 4),
            "duplicate_penalty": round(float(dup_penalty.mean()), 4),
        },
    }
