from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.config import TEXT_LEN_THRESHOLD, TEXT_UNIQUE_RATIO_THRESHOLD


@dataclass
class ColumnTyping:
    numeric: list[str]
    categorical: list[str]
    bool_: list[str]
    text: list[str]


def classify_columns(df: pd.DataFrame, ignore: list[str] | None = None) -> ColumnTyping:
    ignore_set = set(ignore or [])
    numeric: list[str] = []
    categorical: list[str] = []
    bool_: list[str] = []
    text: list[str] = []

    n = max(len(df), 1)
    for col in df.columns:
        if col in ignore_set:
            continue
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            bool_.append(col)
            continue
        if pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
            continue
        if pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            non_null = s.dropna().astype(str)
            if len(non_null) == 0:
                categorical.append(col)
                continue
            mean_len = non_null.str.len().mean()
            unique_ratio = non_null.nunique() / n
            if mean_len >= TEXT_LEN_THRESHOLD and unique_ratio >= TEXT_UNIQUE_RATIO_THRESHOLD:
                text.append(col)
            else:
                categorical.append(col)
        else:
            categorical.append(col)

    return ColumnTyping(numeric=numeric, categorical=categorical, bool_=bool_, text=text)


def build_matrix(
    df: pd.DataFrame,
    label_col: str | None,
    ignore: list[str] | None = None,
    drop_text: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Build a numerical feature matrix from the dataframe.

    Numeric -> StandardScaler.
    Bool -> int.
    Categorical -> OneHotEncoder (handle_unknown='ignore', max_categories=50).
    Text columns are dropped by default in this iteration.
    NaN in numeric -> 0 after scaling, with an indicator column appended.
    """
    excluded = set(ignore or [])
    if label_col:
        excluded.add(label_col)
    cols = [c for c in df.columns if c not in excluded]
    sub = df[cols]

    typing = classify_columns(sub)

    parts: list[np.ndarray] = []
    feature_names: list[str] = []

    if typing.numeric:
        num_df = sub[typing.numeric].apply(pd.to_numeric, errors="coerce")
        was_missing = num_df.isna().astype(np.float32).to_numpy()
        filled = num_df.fillna(num_df.median(numeric_only=True))
        filled = filled.fillna(0.0)
        scaler = StandardScaler()
        scaled = scaler.fit_transform(filled.to_numpy())
        parts.append(scaled.astype(np.float32))
        feature_names.extend(typing.numeric)
        if was_missing.any():
            parts.append(was_missing)
            feature_names.extend([f"{c}__was_missing" for c in typing.numeric])

    if typing.bool_:
        b = sub[typing.bool_].astype("float32").fillna(0.0).to_numpy()
        parts.append(b)
        feature_names.extend(typing.bool_)

    if typing.categorical:
        try:
            ohe = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                max_categories=50,
                min_frequency=2,
            )
            cat_arr = sub[typing.categorical].astype(str).fillna("__nan__").to_numpy()
            enc = ohe.fit_transform(cat_arr).astype(np.float32)
            parts.append(enc)
            feature_names.extend(list(ohe.get_feature_names_out(typing.categorical)))
        except Exception:
            pass

    if not parts:
        return np.zeros((len(df), 0), dtype=np.float32), []

    X = np.hstack(parts).astype(np.float32)
    return X, feature_names
