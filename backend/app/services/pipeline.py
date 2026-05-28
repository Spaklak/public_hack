from __future__ import annotations

import time

from app.metrics import (
    u1_structure,
    u2_missing,
    u3_profiles,
    u4_duplicates,
    u5_quality,
    u6_correlations,
    u7_categorical,
    u8_outliers,
)
from app.metrics.mode_b import anomaly as b_anomaly
from app.metrics.mode_b import balance as b_balance
from app.metrics.mode_b import mutual_info as b_mi
from app.state import DatasetState


def run_u1(state: DatasetState) -> None:
    state.metrics["U1"] = u1_structure.compute(state)


def run_full(
    state: DatasetState,
    epsilon_exact: float = 0.001,
    epsilon_near: float = 0.05,
    include_mahalanobis: bool = True,
    sample_for_neighbors: int | None = None,
) -> dict:
    start = time.time()
    warnings: list[str] = []

    state.metrics["U1"] = u1_structure.compute(state)
    state.metrics["U2"] = u2_missing.compute(state)
    state.metrics["U3"] = u3_profiles.compute(state)
    state.metrics["U4"] = u4_duplicates.compute(
        state,
        epsilon_exact=epsilon_exact,
        epsilon_near=epsilon_near,
        sample_for_neighbors=sample_for_neighbors,
    )
    state.metrics["U5"] = u5_quality.compute(state)
    try:
        state.metrics["U6"] = u6_correlations.compute(state)
    except Exception as e:
        state.metrics["U6"] = {"status": "error", "error": str(e)}
        warnings.append(f"U6 failed: {e}")

    try:
        state.metrics["U7"] = u7_categorical.compute(state)
    except Exception as e:
        state.metrics["U7"] = {"status": "error", "error": str(e)}
        warnings.append(f"U7 failed: {e}")

    try:
        state.metrics["U8"] = u8_outliers.compute(state)
    except Exception as e:
        state.metrics["U8"] = {"status": "error", "error": str(e)}
        warnings.append(f"U8 failed: {e}")

    if state.detected_mode == "B" and state.label_column:
        state.metrics["B.balance"] = b_balance.compute(state)
        try:
            state.metrics["B.mutual_info"] = b_mi.compute(state)
        except Exception as e:
            state.metrics["B.mutual_info"] = {"status": "error", "error": str(e)}
            warnings.append(f"B.mutual_info failed: {e}")
        try:
            state.metrics["B.anomaly"] = b_anomaly.compute(state, include_mahalanobis=include_mahalanobis)
        except Exception as e:
            state.metrics["B.anomaly"] = {"status": "error", "error": str(e)}
            warnings.append(f"B.anomaly failed: {e}")
    else:
        state.metrics.setdefault(
            "B.balance",
            {"status": "not_applicable", "detected_mode": state.detected_mode},
        )

    elapsed_ms = int((time.time() - start) * 1000)
    return {
        "elapsed_ms": elapsed_ms,
        "metric_keys": list(state.metrics.keys()),
        "warnings": warnings,
    }
