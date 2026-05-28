from __future__ import annotations

import re

import pandas as pd

from app.core.preprocess import classify_columns
from app.state import DatasetState


_ORDINAL_PATTERN = re.compile(
    r"(?:^|_)(size|level|rating|grade|tier|risk|priority|age_group|year|month|step|severity)(?:_|$)",
    re.IGNORECASE,
)

RARE_FREQ_THRESHOLD = 0.01
TARGET_CRAMERS_THRESHOLD = 0.30
LOW_CARD_CUTOFF = 30
MID_CARD_CUTOFF = 200
HIGH_CARD_CUTOFF = 1000
ID_RATIO_CUTOFF = 0.8


def _is_ordinal_name(name: str) -> bool:
    return bool(_ORDINAL_PATTERN.search(str(name).lower()))


def _recommend(
    *,
    nunique: int,
    n: int,
    cramers: float,
    is_label: bool,
    looks_like_id: bool,
    is_ordinal: bool,
    rare_share: float,
) -> tuple[str, str]:
    """Return (strategy, reason). Strategy ∈ enc-* domain."""
    if is_label:
        return "drop_or_id", "это сама label-колонка, кодировать её бессмысленно"
    if looks_like_id or (n > 0 and nunique / n > ID_RATIO_CUTOFF):
        return "drop_or_id", f"почти каждое значение уникально ({nunique}/{n}) — скорее всего ID"
    if nunique <= 1:
        return "drop_or_id", "константная колонка, для модели бесполезна"
    if nunique == 2:
        return "label", "бинарный признак — достаточно label encoding"
    if is_ordinal:
        return "label_ordered", "имя выглядит порядковым"
    if nunique <= LOW_CARD_CUTOFF:
        return "ohe", f"низкая кардинальность ({nunique} ≤ {LOW_CARD_CUTOFF}) — one-hot стандарт"
    if nunique <= MID_CARD_CUTOFF:
        if cramers >= TARGET_CRAMERS_THRESHOLD:
            return (
                "target",
                f"средняя кардинальность ({nunique}) + сильная связь с меткой "
                f"(Cramér's V={cramers:.2f}) — target encoding с CV-smoothing",
            )
        hint = (
            "объедините редкие в Other перед OHE" if rare_share > 0.2 else "ohe с осторожностью"
        )
        return "ohe", f"средняя кардинальность ({nunique}), связь с меткой слабая — {hint}"
    if nunique <= HIGH_CARD_CUTOFF:
        return (
            "embedding",
            f"высокая кардинальность ({nunique}) — target-conditional embeddings сохранят сигнал",
        )
    return "embedding", f"очень высокая кардинальность ({nunique}) — embeddings обязательны"


def compute(state: DatasetState) -> dict:
    df = state.df
    n = max(len(df), 1)
    label = state.label_column
    ignore = set(state.ignore_columns or [])

    typing = classify_columns(df, ignore=list(ignore))
    cat_cols = list(typing.categorical) + list(typing.bool_)

    u3_profiles = (state.metrics.get("U3") or {}).get("profiles") or {}
    u6 = state.metrics.get("U6") or {}
    cramers_map: dict[str, float] = u6.get("cramers_v_with_label") or {}
    u2_cols = {c["name"]: c for c in ((state.metrics.get("U2") or {}).get("columns") or [])}

    columns: dict[str, dict] = {}
    n_high_cardinality = 0
    n_drop_candidates = 0
    n_target_candidates = 0

    for col in cat_cols:
        s = df[col]
        non_null = s.dropna()
        nunique = int(non_null.nunique())
        cramers = float(cramers_map.get(col, 0.0))
        u3 = u3_profiles.get(col) or {}
        u2 = u2_cols.get(col) or {}
        rare_share = float(u3.get("rare_share", 0.0))
        top_categories = list(u3.get("top_10", []))[:5]
        missing_pct = float(u2.get("missing_pct", float(s.isna().mean())))

        is_label = bool(label and col == label)
        looks_like_id = "id_like" in (u2.get("flags") or []) or (nunique / n > ID_RATIO_CUTOFF)
        is_ordinal = _is_ordinal_name(col)

        strategy, reason = _recommend(
            nunique=nunique,
            n=n,
            cramers=cramers,
            is_label=is_label,
            looks_like_id=looks_like_id,
            is_ordinal=is_ordinal,
            rare_share=rare_share,
        )

        if nunique > LOW_CARD_CUTOFF:
            n_high_cardinality += 1
        if strategy == "drop_or_id":
            n_drop_candidates += 1
        if strategy == "target":
            n_target_candidates += 1

        columns[col] = {
            "type": "bool" if col in typing.bool_ else "categorical",
            "cardinality": nunique,
            "cardinality_ratio": round(nunique / n, 4),
            "missing_pct": round(missing_pct, 4),
            "rare_share": round(rare_share, 4),
            "top_categories": top_categories,
            "cramers_v": round(cramers, 4),
            "is_label": is_label,
            "looks_like_id": bool(looks_like_id),
            "is_ordinal_name": is_ordinal,
            "recommended_encoding": strategy,
            "reason": reason,
        }

    ordered = dict(
        sorted(
            columns.items(),
            key=lambda kv: (-kv[1]["cardinality"], kv[0]),
        )
    )

    return {
        "columns": ordered,
        "summary": {
            "n_categorical": len(cat_cols),
            "n_high_cardinality": n_high_cardinality,
            "n_drop_candidates": n_drop_candidates,
            "n_target_candidates": n_target_candidates,
            "label_column": label,
        },
        "thresholds": {
            "low_card": LOW_CARD_CUTOFF,
            "mid_card": MID_CARD_CUTOFF,
            "high_card": HIGH_CARD_CUTOFF,
            "target_cramers": TARGET_CRAMERS_THRESHOLD,
            "id_ratio": ID_RATIO_CUTOFF,
            "rare_freq": RARE_FREQ_THRESHOLD,
        },
    }
