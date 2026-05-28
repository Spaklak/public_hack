from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.actions.base import (
    ActionResult,
    bad_request,
    make_new_version,
    require_label,
)
from app.state import DatasetState


RANDOM_SEED = 42
SMOTE_MIN_NEIGHBORS = 5
ALLOWED_METHODS = {"oversample", "undersample", "smote"}


def _class_counts(df: pd.DataFrame, label: str) -> dict[Any, int]:
    """Возвращает counts по классам в исходном порядке появления."""
    counts = df[label].value_counts(dropna=False).to_dict()
    return {k: int(v) for k, v in counts.items()}


def _random_oversample(df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict]:
    """Дублирует строки минорных классов с заменой до уровня самого крупного класса.

    Самое понятное объяснение для пользователя: «было bad=20, ok=180 →
    bad=180 (дублируем недостающие 160), ok=180».
    """
    counts = _class_counts(df, label)
    if not counts:
        bad_request("label column has no values")
    target = max(counts.values())

    pieces: list[pd.DataFrame] = []
    counts_after: dict[Any, int] = {}
    for cls, n in counts.items():
        cls_df = df[df[label] == cls]
        if n < target:
            need = target - n
            extra = cls_df.sample(n=need, replace=True, random_state=RANDOM_SEED)
            cls_df = pd.concat([cls_df, extra], ignore_index=False)
        pieces.append(cls_df)
        counts_after[cls] = len(cls_df)

    out = pd.concat(pieces, ignore_index=False)
    # Перемешиваем, иначе классы пойдут блоком и стратификация в CV может сюрпризить.
    out = out.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    return out, {"counts_after": counts_after}


def _random_undersample(df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict]:
    """Урезает мажорные классы до уровня самого мелкого."""
    counts = _class_counts(df, label)
    if not counts:
        bad_request("label column has no values")
    target = min(counts.values())
    if target < 2:
        bad_request(f"minimum class has only {target} samples — undersampling would erase data")

    pieces: list[pd.DataFrame] = []
    counts_after: dict[Any, int] = {}
    for cls, n in counts.items():
        cls_df = df[df[label] == cls]
        if n > target:
            cls_df = cls_df.sample(n=target, replace=False, random_state=RANDOM_SEED)
        pieces.append(cls_df)
        counts_after[cls] = len(cls_df)

    out = pd.concat(pieces, ignore_index=False)
    out = out.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    return out, {"counts_after": counts_after}


def _smote_resample(
    df: pd.DataFrame, label: str, ignore: list[str]
) -> tuple[pd.DataFrame, dict]:
    """SMOTE через imblearn.SMOTENC — синтетические образцы минорных классов.

    Для категориальных колонок используем SMOTENC (он копирует значения у nearest
    neighbour, без линейной интерполяции). Если в датасете < `SMOTE_MIN_NEIGHBORS+1`
    объектов в минорном классе — выкидываем понятную ошибку, чтобы юзер пошёл
    в oversample.
    """
    try:
        from imblearn.over_sampling import SMOTE, SMOTENC
    except ImportError as e:
        bad_request(f"SMOTE недоступен: установите imbalanced-learn ({e})")
        return  # type: ignore[return-value]

    counts = _class_counts(df, label)
    min_count = min(counts.values()) if counts else 0
    if min_count < SMOTE_MIN_NEIGHBORS + 1:
        bad_request(
            f"для SMOTE нужно ≥{SMOTE_MIN_NEIGHBORS + 1} объектов в минорном классе, "
            f"сейчас минимум: {min_count}. Попробуй random oversample."
        )

    excluded = set(ignore or []) | {label}
    feature_cols = [c for c in df.columns if c not in excluded]
    if not feature_cols:
        bad_request("нет признаков для SMOTE (все колонки в ignore или label)")

    X = df[feature_cols].copy()
    y = df[label].copy()

    # Определяем категориальные индексы — SMOTENC требует именно индексов колонок.
    cat_mask = []
    for col in feature_cols:
        s = X[col]
        is_cat = not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
        cat_mask.append(is_cat)
    cat_indices = [i for i, m in enumerate(cat_mask) if m]

    # Numeric NaN → median (SMOTE не работает с NaN).
    for i, col in enumerate(feature_cols):
        if not cat_mask[i]:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            if X[col].isna().any():
                X[col] = X[col].fillna(float(X[col].median()) if X[col].notna().any() else 0.0)
        else:
            # SMOTENC принимает категориальные как строки. NaN → 'Unknown' (sentinel).
            if X[col].isna().any():
                X[col] = X[col].fillna("Unknown")
            X[col] = X[col].astype("object")

    try:
        if cat_indices:
            sampler = SMOTENC(
                categorical_features=cat_indices,
                random_state=RANDOM_SEED,
                k_neighbors=SMOTE_MIN_NEIGHBORS,
            )
        else:
            sampler = SMOTE(random_state=RANDOM_SEED, k_neighbors=SMOTE_MIN_NEIGHBORS)
        X_res, y_res = sampler.fit_resample(X, y)
    except Exception as e:
        bad_request(f"SMOTE не смог пересэмплить: {e}. Попробуй random oversample.")
        return  # type: ignore[return-value]

    out = pd.DataFrame(X_res, columns=feature_cols)
    out[label] = y_res
    # Восстановим dtype'ы как можно ближе к исходным.
    for i, col in enumerate(feature_cols):
        if not cat_mask[i]:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    # Перемешиваем и сбрасываем индекс.
    out = out.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    counts_after = _class_counts(out, label)
    return out, {"counts_after": counts_after}


def apply(state: DatasetState, params: dict[str, Any]) -> ActionResult:
    """Балансировка классов через random oversample / undersample / SMOTE.

    Параметры:
      method: "oversample" (default) | "undersample" | "smote"
    """
    label = require_label(state)
    method = (params.get("method") or "oversample").lower()
    if method not in ALLOWED_METHODS:
        bad_request(f"'method' must be one of {sorted(ALLOWED_METHODS)}")

    df = state.df
    counts_before = _class_counts(df, label)
    if len(counts_before) < 2:
        bad_request("нужно минимум 2 класса в label для балансировки")

    if method == "oversample":
        df_new, info = _random_oversample(df, label)
    elif method == "undersample":
        df_new, info = _random_undersample(df, label)
    else:  # smote
        df_new, info = _smote_resample(df, label, state.ignore_columns or [])

    counts_after: dict = info["counts_after"]
    rows_added = int(len(df_new) - len(df))

    new_state = make_new_version(
        state,
        df_new,
        action_name="balance_classes",
        params={"method": method},
        extra_log={
            "method": method,
            "counts_before": {str(k): v for k, v in counts_before.items()},
            "counts_after": {str(k): v for k, v in counts_after.items()},
            "rows_before": int(len(df)),
            "rows_after": int(len(df_new)),
            "rows_delta": rows_added,
        },
    )
    return ActionResult(
        new_state=new_state,
        warnings=[],
        extra_log={
            "method": method,
            "rows_delta": rows_added,
            "rows_after": int(len(df_new)),
        },
    )
