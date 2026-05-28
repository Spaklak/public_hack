from __future__ import annotations

from typing import Any

import numpy as np

from app.actions.base import ActionResult, bad_request, make_new_version
from app.metrics import u5_quality
from app.state import DatasetState


def apply(state: DatasetState, params: dict[str, Any]) -> ActionResult:
    """Drop rows whose quality score is below the threshold.

    Params:
      threshold: float in [0, 1], default 0.3.
    """
    try:
        threshold = float(params.get("threshold", 0.3))
    except (TypeError, ValueError):
        bad_request("'threshold' must be a number")
        return  # for type checker

    if not (0.0 <= threshold <= 1.0):
        bad_request("'threshold' must be in [0, 1]")

    quality = state.extras.get("quality_score")
    if quality is None:
        u5_quality.compute(state)
        quality = state.extras.get("quality_score")
    if quality is None:
        bad_request("could not compute quality score")

    quality = np.asarray(quality, dtype=np.float64)
    if len(quality) != len(state.df):
        bad_request("quality vector length does not match dataset; re-run /analyze")

    mask_drop = quality < threshold
    n_removed = int(mask_drop.sum())
    if n_removed == 0:
        bad_request(f"no rows below quality threshold {threshold}")
    if n_removed == len(state.df):
        bad_request(f"all rows below threshold {threshold} — refusing to wipe dataset")

    df_new = state.df.loc[~mask_drop].reset_index(drop=True)

    new_state = make_new_version(
        state,
        df_new,
        action_name="filter_quality",
        params={"threshold": threshold},
        extra_log={"threshold": threshold, "removed_rows": n_removed},
    )
    return ActionResult(
        new_state=new_state,
        warnings=[],
        extra_log={"removed_rows": n_removed, "threshold": threshold},
    )
