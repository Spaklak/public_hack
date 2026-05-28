"""Helpers for verify_node — quick probe snapshot + hard-reject predicates.

`quick_probe_snapshot` строит минимальный partial-metrics dict, совместимый по
shape с тем, что читает `app/services/diff.py:diff_metrics`. Дорогие метрики
(MI, shadow, U7) НЕ считаются — diff_metrics корректно их пропустит.
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def quick_probe_snapshot(df: pd.DataFrame, label_column: str | None) -> dict[str, Any]:
    """Compute cheap headline metrics on a probe DataFrame.

    Returns dict with the keys that diff_metrics reads from each side:
      U1.n_rows / U1.n_features
      U4.exact_count
      U2.rows_with_any_missing
      B.balance.IR / B.balance.p_emp (if label is present)
      U5.mean (mean quality_score — NOT computed here; left None to be skipped)
    """
    n_rows = int(len(df))
    n_features = int(len(df.columns))

    # exact dup count — cheap on probe
    try:
        exact_count = int(df.duplicated(keep="first").sum())
    except Exception:
        exact_count = 0

    # rows with any missing
    try:
        rows_with_any_missing = int(df.isna().any(axis=1).sum())
    except Exception:
        rows_with_any_missing = 0

    snapshot: dict[str, Any] = {
        "U1": {"n_rows": n_rows, "n_features": n_features},
        "U4": {"exact_count": exact_count},
        "U2": {"rows_with_any_missing": rows_with_any_missing},
    }

    # Balance (если есть label и он в колонках)
    if label_column and label_column in df.columns:
        try:
            counts = df[label_column].value_counts(dropna=False)
            total = int(counts.sum())
            if total > 0:
                p_emp = {str(k): float(v) / total for k, v in counts.items()}
                max_p = max(p_emp.values())
                min_p = min(p_emp.values())
                ir = (max_p / min_p) if min_p > 0 else None
                snapshot["B.balance"] = {
                    "IR": ir,
                    "p_emp": p_emp,
                }
        except Exception:
            pass

    return snapshot


def hard_reject_reason(
    probe_snapshot: dict[str, Any],
    state_label_column: str | None,
    state_metrics: dict | None,
) -> str | None:
    """Return reject reason if the write proposal is catastrophic, else None.

    Triggers:
      - n_rows == 0
      - label column disappeared while it was set on the state
      - n_features < 2
    """
    u1 = probe_snapshot.get("U1") or {}
    n_rows = u1.get("n_rows")
    n_features = u1.get("n_features")

    if n_rows == 0:
        return "После применения кода в датасете 0 строк — это уничтожение данных."
    if isinstance(n_features, int) and n_features < 2:
        return f"После применения кода осталось {n_features} колонок — это слишком мало для обучения."

    if state_label_column:
        # Если label был, но в probe-снэпшоте B.balance отсутствует — значит,
        # колонка пропала из df.
        if "B.balance" not in probe_snapshot:
            return f"Целевая колонка `{state_label_column}` исчезла после применения кода."

    return None
