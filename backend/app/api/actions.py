from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException

from app.actions import ACTIONS, get_action
from app.api._common import ensure_state, to_jsonable
from app.schemas import (
    ActionRequest,
    ActionResponse,
    LineageItem,
    LineageResponse,
)
from app.services.diff import diff_metrics
from app.services.pipeline import run_full
from app.state import STORE


router = APIRouter(prefix="/datasets", tags=["actions"])


@router.get("/{version_id}/actions")
def list_actions() -> dict:
    return {"actions": sorted(ACTIONS.keys())}


@router.post("/{version_id}/actions/{action_name}", response_model=ActionResponse)
def run_action(version_id: str, action_name: str, body: ActionRequest | None = None) -> ActionResponse:
    state = ensure_state(version_id)
    fn = get_action(action_name)
    if fn is None:
        raise HTTPException(status_code=404, detail=f"unknown action '{action_name}'")

    body = body or ActionRequest()
    params = body.params or {}

    before_metrics = dict(state.metrics) if state.metrics else {}

    start = time.time()
    result = fn(state, params)
    new_state = result.new_state

    pipeline_result = run_full(new_state)
    elapsed_ms = int((time.time() - start) * 1000)

    diff = diff_metrics(before_metrics, new_state.metrics)

    warnings = [*result.warnings, *pipeline_result.get("warnings", [])]

    return ActionResponse(
        version_id=new_state.version_id,
        parent_version_id=state.version_id,
        action_name=action_name,
        elapsed_ms=elapsed_ms,
        metric_keys=pipeline_result.get("metric_keys", []),
        warnings=warnings,
        diff=to_jsonable(diff),
        n_rows=int(len(new_state.df)),
        n_cols=int(len(new_state.df.columns)),
    )


def _key_metrics(state) -> dict:
    m = state.metrics or {}
    out: dict = {}
    u1 = m.get("U1") or {}
    if "n_rows" in u1:
        out["n_rows"] = u1.get("n_rows")
    if "n_features" in u1:
        out["n_cols"] = u1.get("n_features")
    b_bal = m.get("B.balance") or {}
    if "IR" in b_bal:
        out["ir"] = b_bal.get("IR")
    u5 = m.get("U5") or {}
    if "mean" in u5:
        out["mean_quality"] = u5.get("mean")
    u4 = m.get("U4") or {}
    if "exact_count" in u4:
        out["exact_duplicates"] = u4.get("exact_count")
    shadow = m.get("B.shadow") or {}
    p_err = shadow.get("p_err") if isinstance(shadow, dict) else None
    if isinstance(p_err, dict) and "mean" in p_err:
        out["mean_p_err"] = p_err.get("mean")
    return out


def _created_at(state) -> str | None:
    fm = state.file_meta or {}
    return fm.get("created_at") or fm.get("uploaded_at")


def _n_features(state) -> int:
    """Активные колонки = всего − ignore − label."""
    df_cols = set(state.df.columns)
    ignore = set(state.ignore_columns or []) & df_cols
    label_in = 1 if (state.label_column and state.label_column in df_cols) else 0
    return max(0, len(df_cols) - len(ignore) - label_in)


@router.get("/{version_id}/lineage", response_model=LineageResponse)
def get_lineage(version_id: str) -> LineageResponse:
    """Возвращает все версии, происходящие от того же первоначального аплоада,
    что и `version_id`. Это поддерживает «git-like» историю: если пользователь
    откатился к предыдущей версии и сделал новое действие, образовавшаяся
    ветка не теряется — она просто помечается `is_on_current_path=false`.

    Сортировка: по created_at (старые первыми). Это даёт стабильный таймлайн
    «снизу вверх» в UI.
    """
    state = ensure_state(version_id)
    origin = (state.file_meta or {}).get("origin_version_id") or state.version_id

    # Текущий путь: walk parents от запрошенной версии до root.
    current_path: set[str] = set()
    cur = state
    while cur is not None:
        current_path.add(cur.version_id)
        if cur.parent_version_id is None:
            break
        cur = STORE.get(cur.parent_version_id)

    # Все версии, связанные с этим origin (включая сам origin).
    related = []
    for s in STORE.values():
        s_origin = (s.file_meta or {}).get("origin_version_id") or s.version_id
        if s_origin == origin:
            related.append(s)
    # Стабильная сортировка: created_at ASC; пустые в конец.
    related.sort(key=lambda s: _created_at(s) or "")

    items = []
    for s in related:
        items.append(
            LineageItem(
                version_id=s.version_id,
                parent_version_id=s.parent_version_id,
                action_name=s.action_name,
                action_params=to_jsonable(s.action_params) if s.action_params else None,
                created_at=_created_at(s),
                n_rows=int(len(s.df)),
                n_cols=int(len(s.df.columns)),
                n_features=_n_features(s),
                key_metrics=to_jsonable(_key_metrics(s)),
                is_on_current_path=(s.version_id in current_path),
                is_current=(s.version_id == state.version_id),
            )
        )
    return LineageResponse(
        versions=items,
        current_version_id=state.version_id,
        origin_version_id=origin,
    )
