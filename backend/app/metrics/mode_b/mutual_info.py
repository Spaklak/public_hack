from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

from app.core.preprocess import build_matrix, classify_columns
from app.state import DatasetState


LEAKAGE_THRESHOLD = 0.95
UNINFORMATIVE_THRESHOLD = 0.01


def _label_entropy(y_enc: np.ndarray) -> float:
    _, counts = np.unique(y_enc, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def compute(state: DatasetState) -> dict:
    label = state.label_column
    df = state.df
    if not label or label not in df.columns:
        return {"status": "no_label"}

    typing = classify_columns(df, ignore=[*state.ignore_columns, label])
    feature_cols = typing.numeric + typing.categorical + typing.bool_
    if not feature_cols:
        return {"status": "no_features"}

    sub = df[feature_cols + [label]].dropna(subset=[label])
    if sub.empty:
        return {"status": "empty"}

    X, _ = build_matrix(sub[feature_cols], label_col=None, ignore=state.ignore_columns)
    if X.shape[1] == 0:
        return {"status": "empty_matrix"}

    y = sub[label].astype(str)
    y_enc = LabelEncoder().fit_transform(y)
    h_y = _label_entropy(y_enc)

    per_col_scores: dict[str, float] = {}
    for col in feature_cols:
        col_X, _ = build_matrix(sub[[col]], label_col=None, ignore=state.ignore_columns)
        if col_X.shape[1] == 0:
            per_col_scores[col] = 0.0
            continue
        try:
            mi = mutual_info_classif(col_X, y_enc, random_state=42, n_neighbors=3)
            per_col_scores[col] = float(mi.max()) if mi.size else 0.0
        except Exception:
            per_col_scores[col] = 0.0

    normalized = {
        c: round(float(np.clip(v / h_y, 0.0, 1.0)) if h_y > 0 else 0.0, 4)
        for c, v in per_col_scores.items()
    }
    raw = {c: round(v, 4) for c, v in per_col_scores.items()}
    max_val = max(normalized.values()) if normalized else 0.0

    uninformative = [c for c, v in normalized.items() if v < UNINFORMATIVE_THRESHOLD]
    leakage_suspects = [c for c, v in normalized.items() if v > LEAKAGE_THRESHOLD]

    return {
        "scores_normalized": normalized,
        "scores_raw": raw,
        "label_entropy": round(h_y, 4),
        "max_value": round(max_val, 4),
        "flags": {
            "uninformative": uninformative,
            "leakage_suspects": leakage_suspects,
        },
    }
