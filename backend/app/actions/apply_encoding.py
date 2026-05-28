"""Apply per-column encoding strategies to categorical/bool columns.

Принимает `{strategies: {column: strategy}}`. Каждой колонке свой план:
  - "label" / "label_ordered" → OrdinalEncoder, целочисленный заменитель
  - "ohe"                     → pd.get_dummies (cap_categories=30, rare → __other__)
  - "target"                  → sklearn.preprocessing.TargetEncoder(cv=5) — leak-free
  - "embedding"               → TargetEncoder(target_type='multiclass') — K выходных колонок
  - "drop_or_id"              → колонка идёт в ignore_columns (soft delete)

Все преобразования применяются к одной копии DataFrame; затем `make_new_version`
создаёт новую версию датасета. Исходные категориальные колонки добавляются в
`ignore_columns` (soft delete), новые числовые колонки — физически в DataFrame.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

try:
    from sklearn.preprocessing import TargetEncoder  # sklearn ≥1.3

    HAS_TARGET_ENCODER = True
except ImportError:
    HAS_TARGET_ENCODER = False

from app.actions.base import ActionResult, bad_request, make_new_version
from app.state import DatasetState


ALLOWED_STRATEGIES = {
    "label", "label_ordered", "ohe", "target", "embedding", "drop_or_id",
}

OHE_MAX_CATEGORIES = 30
OHE_RARE_FREQ = 0.01


def _encode_label(df: pd.DataFrame, col: str) -> tuple[pd.DataFrame, str]:
    """OrdinalEncoder с NaN → -1. Возвращает (df с новой колонкой, имя новой колонки)."""
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    arr = df[[col]].astype("object").where(df[[col]].notna(), other="__nan__")
    encoded = enc.fit_transform(arr.to_numpy())
    new_col = f"{col}__enc"
    df[new_col] = encoded.ravel().astype(np.int32)
    return df, new_col


def _encode_ohe(df: pd.DataFrame, col: str) -> tuple[pd.DataFrame, list[str]]:
    """pd.get_dummies с группировкой редких категорий в `__other__`."""
    s = df[col].astype("object").where(df[col].notna(), other="__nan__").astype(str)
    freq = s.value_counts(normalize=True)
    # Если категорий больше OHE_MAX_CATEGORIES — оставляем top-(max-1), остальное в __other__.
    if len(freq) > OHE_MAX_CATEGORIES:
        keep = set(freq.head(OHE_MAX_CATEGORIES - 1).index)
        s = s.where(s.isin(keep), other="__other__")
    else:
        # Дополнительно сворачиваем категории с частотой < OHE_RARE_FREQ
        rare = set(freq[freq < OHE_RARE_FREQ].index)
        if rare:
            s = s.where(~s.isin(rare), other="__other__")
    dummies = pd.get_dummies(s, prefix=col, dtype=np.int8)
    new_cols = list(dummies.columns)
    df = df.drop(columns=[col] if col in df.columns else [], errors="ignore")  # сначала удалим
    df = pd.concat([df, dummies], axis=1)
    return df, new_cols


def _encode_target(
    df: pd.DataFrame, col: str, y: pd.Series, multiclass: bool
) -> tuple[pd.DataFrame, list[str]]:
    """TargetEncoder(cv=5). Для binary возвращает 1 колонку, для multiclass — K."""
    if not HAS_TARGET_ENCODER:
        bad_request(f"sklearn.preprocessing.TargetEncoder недоступен (sklearn < 1.3); стратегия 'target'/'embedding' для '{col}' не поддерживается")
    s = df[[col]].astype("object").where(df[[col]].notna(), other="__nan__")
    target_type = "multiclass" if multiclass else "auto"
    te = TargetEncoder(cv=5, random_state=42, target_type=target_type)
    encoded = te.fit_transform(s.to_numpy(), y.to_numpy())
    if encoded.ndim == 1 or encoded.shape[1] == 1:
        new_col = f"{col}__target"
        df[new_col] = np.asarray(encoded, dtype=np.float32).ravel()
        return df, [new_col]
    # multiclass → K columns
    new_cols: list[str] = []
    for k in range(encoded.shape[1]):
        cls = str(te.classes_[k]) if hasattr(te, "classes_") and k < len(te.classes_) else f"c{k}"
        new_col = f"{col}__emb_{cls}"
        df[new_col] = np.asarray(encoded[:, k], dtype=np.float32)
        new_cols.append(new_col)
    return df, new_cols


def apply(state: DatasetState, params: dict[str, Any]) -> ActionResult:
    raw_strategies = params.get("strategies")
    if not isinstance(raw_strategies, dict) or not raw_strategies:
        bad_request("'strategies' должен быть непустым словарём {column: strategy}")

    label = state.label_column
    df = state.df
    df_new = df.copy()
    audit: list[dict] = []
    new_ignore = list(state.ignore_columns or [])

    # Если хоть одна target/embedding-стратегия — нужна метка.
    needs_label = any(s in ("target", "embedding") for s in raw_strategies.values())
    y_series: pd.Series | None = None
    multiclass = False
    if needs_label:
        if not label or label not in df.columns:
            bad_request("стратегии 'target' / 'embedding' требуют заданной label-колонки")
        y_series = df[label].astype("object")
        n_classes = int(y_series.dropna().nunique())
        multiclass = n_classes > 2

    for col, strategy in raw_strategies.items():
        if not isinstance(col, str) or col not in df_new.columns:
            audit.append({"column": col, "strategy": strategy, "status": "skipped", "reason": "колонки нет в датасете"})
            continue
        if strategy not in ALLOWED_STRATEGIES:
            audit.append({"column": col, "strategy": strategy, "status": "skipped", "reason": "неизвестная стратегия"})
            continue
        if col == label:
            audit.append({"column": col, "strategy": strategy, "status": "skipped", "reason": "это label-колонка"})
            continue

        try:
            if strategy == "drop_or_id":
                if col not in new_ignore:
                    new_ignore.append(col)
                audit.append({"column": col, "strategy": "drop_or_id", "status": "ok",
                              "note": "колонка перемещена в ignore_columns (soft delete)"})
                continue

            if strategy in ("label", "label_ordered"):
                df_new, new_col = _encode_label(df_new, col)
                if col not in new_ignore:
                    new_ignore.append(col)
                audit.append({"column": col, "strategy": strategy, "status": "ok",
                              "new_columns": [new_col], "note": "исходная колонка → ignore"})
                continue

            if strategy == "ohe":
                df_new, new_cols = _encode_ohe(df_new, col)
                # исходная колонка уже удалена внутри _encode_ohe (через drop+concat)
                audit.append({"column": col, "strategy": "ohe", "status": "ok",
                              "new_columns": new_cols, "note": f"+{len(new_cols)} OHE-колонок, исходная удалена"})
                continue

            if strategy in ("target", "embedding"):
                df_new, new_cols = _encode_target(
                    df_new, col, y_series, multiclass=(strategy == "embedding" and multiclass),
                )
                if col not in new_ignore:
                    new_ignore.append(col)
                audit.append({"column": col, "strategy": strategy, "status": "ok",
                              "new_columns": new_cols, "note": f"+{len(new_cols)} target-колонок, исходная → ignore"})
                continue
        except Exception as e:  # noqa: BLE001 — surface as audit entry
            audit.append({"column": col, "strategy": strategy, "status": "error", "error": str(e)[:200]})

    # Если ни одно преобразование не прошло успешно — возвращаем ошибку.
    if not any(entry.get("status") == "ok" for entry in audit):
        bad_request(f"ни одно кодирование не применилось — детали в audit: {audit[:5]}")

    new_state = make_new_version(
        state,
        df_new,
        action_name="apply_encoding",
        params={"strategies": dict(raw_strategies)},
        ignore_overrides=new_ignore,
        extra_log={"audit": audit, "applied": len([a for a in audit if a.get("status") == "ok"])},
    )
    return ActionResult(
        new_state=new_state,
        warnings=[],
        extra_log={"applied": len([a for a in audit if a.get("status") == "ok"]),
                   "skipped": len([a for a in audit if a.get("status") != "ok"])},
    )
