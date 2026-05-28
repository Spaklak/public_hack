from __future__ import annotations

import math

import numpy as np
from fastapi import HTTPException

from app.state import STORE, DatasetState


def ensure_state(version_id: str) -> DatasetState:
    state = STORE.get(version_id)
    if not state:
        raise HTTPException(status_code=404, detail=f"version_id '{version_id}' not found")
    return state


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj
