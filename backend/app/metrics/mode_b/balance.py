from __future__ import annotations

import numpy as np
import pandas as pd

from app.state import DatasetState


def compute(state: DatasetState) -> dict:
    label = state.label_column
    if not label or label not in state.df.columns:
        return {"status": "no_label"}
    y = state.df[label].dropna()
    if y.empty:
        return {"status": "empty_label"}

    counts = y.astype(str).value_counts().sort_index()
    classes = counts.index.tolist()
    n = int(counts.sum())
    p_emp = (counts / n).to_dict()

    p_arr = np.array(list(p_emp.values()), dtype=np.float64)
    K = len(p_arr)

    IR = float(p_arr.max() / p_arr.min()) if p_arr.min() > 0 else float("inf")

    if state.target_distribution:
        target = {str(c): float(state.target_distribution.get(str(c), 1.0 / K)) for c in classes}
    else:
        target = {c: 1.0 / K for c in classes}

    deficit = {}
    for c in classes:
        t = target[c]
        deficit[c] = round(max(0.0, (t - p_emp[c]) / t) if t > 0 else 0.0, 4)

    return {
        "n": n,
        "classes": classes,
        "counts": {c: int(v) for c, v in counts.items()},
        "p_emp": {c: round(float(v), 4) for c, v in p_emp.items()},
        "target_distribution": {c: round(v, 4) for c, v in target.items()},
        "IR": round(IR, 4) if np.isfinite(IR) else None,
        "deficit_per_class": deficit,
    }
