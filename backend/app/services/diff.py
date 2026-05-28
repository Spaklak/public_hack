from __future__ import annotations

from typing import Any


def _g(d: dict | None, *path, default=None):
    cur: Any = d
    for p in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p)
    return cur if cur is not None else default


def _scalar_mi_mean(mi: dict | None) -> float | None:
    if not isinstance(mi, dict):
        return None
    scores = mi.get("scores_normalized") or {}
    if not scores:
        return None
    try:
        vals = [float(v) for v in scores.values()]
        return sum(vals) / len(vals) if vals else None
    except Exception:
        return None


def _entry(before: Any, after: Any) -> dict | None:
    if before is None and after is None:
        return None
    try:
        b = float(before) if before is not None else None
        a = float(after) if after is not None else None
    except Exception:
        return {"before": before, "after": after, "delta": None}
    delta = (a - b) if (a is not None and b is not None) else None
    return {
        "before": round(b, 6) if b is not None else None,
        "after": round(a, 6) if a is not None else None,
        "delta": round(delta, 6) if delta is not None else None,
    }


def diff_metrics(before: dict | None, after: dict | None) -> dict:
    """Compact diff of headline scalars across two metric snapshots.

    Returns a dict where each value is {before, after, delta} or null entries
    are omitted. Tolerant to missing or partial snapshots.
    """
    before = before or {}
    after = after or {}

    pairs: dict[str, tuple[Any, Any]] = {
        "n_rows":           (_g(before, "U1", "n_rows"),                _g(after, "U1", "n_rows")),
        "n_cols":           (_g(before, "U1", "n_features"),             _g(after, "U1", "n_features")),
        "ir":               (_g(before, "B.balance", "IR"),              _g(after, "B.balance", "IR")),
        "mean_quality":     (_g(before, "U5", "mean"),                   _g(after, "U5", "mean")),
        "exact_duplicates": (_g(before, "U4", "exact_count"),            _g(after, "U4", "exact_count")),
        "near_duplicates":  (_g(before, "U4", "near_count"),             _g(after, "U4", "near_count")),
        "mean_mi":          (_scalar_mi_mean(before.get("B.mutual_info")), _scalar_mi_mean(after.get("B.mutual_info"))),
        "mean_p_err":       (_g(before, "B.shadow", "p_err", "mean"),    _g(after, "B.shadow", "p_err", "mean")),
        "missing_rows":     (_g(before, "U2", "rows_with_any_missing"),  _g(after, "U2", "rows_with_any_missing")),
    }

    out: dict[str, dict] = {}
    for key, (b, a) in pairs.items():
        entry = _entry(b, a)
        if entry is None:
            continue
        out[key] = entry
    return out
