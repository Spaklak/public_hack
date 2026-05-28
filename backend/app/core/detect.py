from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from app.config import LABEL_SCORE_ACCEPT


PROB_COL_RE = re.compile(r"^(p_class_\d+|prob_\d+|p_\d+)$", re.IGNORECASE)
PRED_COL_NAMES = {"y_pred", "prediction", "predicted", "pred"}
ID_COL_HINTS = {"id", "uuid", "row_id"}

LABEL_NAME_HINTS = {
    "label", "target", "class", "y", "outcome",
}
LABEL_NAME_SUFFIXES = ("_label", "_target", "_class", "_level", "_risk", "_category")
LABEL_NAME_PREFIXES = ("is_", "has_")


@dataclass
class LabelCandidate:
    column: str
    score: float
    reason: str


def _is_id_like(series: pd.Series, name: str) -> bool:
    n = len(series)
    if n == 0:
        return False
    if series.nunique(dropna=True) >= n * 0.99:
        return True
    lowered = name.lower()
    if lowered in ID_COL_HINTS or lowered.endswith("_id"):
        return series.nunique(dropna=True) >= max(10, n * 0.5)
    return False


def _name_score(name: str) -> tuple[float, str]:
    lowered = name.lower()
    if lowered in LABEL_NAME_HINTS:
        return 0.6, "name match"
    for suf in LABEL_NAME_SUFFIXES:
        if lowered.endswith(suf):
            return 0.55, f"name suffix '{suf}'"
    for pre in LABEL_NAME_PREFIXES:
        if lowered.startswith(pre):
            return 0.5, f"name prefix '{pre}'"
    return 0.0, ""


def _cardinality_score(series: pd.Series) -> tuple[float, str]:
    n = max(len(series), 1)
    nu = series.nunique(dropna=True)
    if nu < 2:
        return -1.0, "single value"
    upper = max(20, int(0.02 * n))
    if 2 <= nu <= upper:
        return 0.2, f"{nu} unique (low cardinality)"
    if nu <= upper * 5:
        return 0.05, f"{nu} unique (medium cardinality)"
    return -0.2, f"{nu} unique (high cardinality)"


def _missing_penalty(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    miss = series.isna().mean()
    if miss > 0.5:
        return -0.5
    if miss > 0.2:
        return -0.2
    return 0.0


def rank_labels(df: pd.DataFrame, exclude: list[str] | None = None) -> list[LabelCandidate]:
    exclude_set = set(exclude or [])
    out: list[LabelCandidate] = []
    n_cols = len(df.columns)
    for pos, col in enumerate(df.columns):
        if col in exclude_set:
            continue
        s = df[col]
        if _is_id_like(s, col):
            continue
        name_s, name_reason = _name_score(col)
        if name_s < 0:
            continue
        card_s, card_reason = _cardinality_score(s)
        if card_s < 0 and name_s == 0:
            continue
        miss_s = _missing_penalty(s)
        position_bonus = 0.05 * (pos / max(n_cols - 1, 1))
        is_obj_or_bool = pd.api.types.is_object_dtype(s) or pd.api.types.is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)
        type_bonus = 0.1 if is_obj_or_bool else 0.0
        score = name_s + card_s + miss_s + position_bonus + type_bonus
        if score <= 0:
            continue
        reasons = [r for r in [name_reason, card_reason, "right-of-frame" if pos > n_cols * 0.5 else None] if r]
        if is_obj_or_bool:
            reasons.append("categorical/bool")
        out.append(LabelCandidate(column=col, score=round(score, 3), reason="; ".join(reasons)))
    out.sort(key=lambda c: (-c.score, -list(df.columns).index(c.column)))
    return out


def _probs_sum_to_one(df: pd.DataFrame) -> bool:
    sums = df.sum(axis=1)
    return float(sums.between(0.95, 1.05).mean()) > 0.95


def detect_mode_and_label(df: pd.DataFrame) -> dict:
    prob_cols = [c for c in df.columns if PROB_COL_RE.match(str(c))]
    if len(prob_cols) >= 2 and _probs_sum_to_one(df[prob_cols]):
        candidates = rank_labels(df, exclude=prob_cols)
        label = candidates[0].column if candidates and candidates[0].score >= LABEL_SCORE_ACCEPT else None
        return {
            "mode": "A1",
            "label": label,
            "pred": None,
            "prob_cols": prob_cols,
            "candidates": candidates,
            "needs_confirmation": label is None,
        }

    pred_col = next((c for c in df.columns if str(c).lower() in PRED_COL_NAMES), None)
    candidates = rank_labels(df, exclude=[pred_col] if pred_col else [])
    label = candidates[0].column if candidates and candidates[0].score >= LABEL_SCORE_ACCEPT else None

    if pred_col and label:
        return {
            "mode": "A2", "label": label, "pred": pred_col, "prob_cols": [],
            "candidates": candidates, "needs_confirmation": False,
        }
    if label:
        return {
            "mode": "B", "label": label, "pred": None, "prob_cols": [],
            "candidates": candidates, "needs_confirmation": False,
        }
    return {
        "mode": "C", "label": None, "pred": None, "prob_cols": [],
        "candidates": candidates, "needs_confirmation": True,
    }
