"""Agent chat endpoints.

POST /datasets/{vid}/agent/chat         — send a message (REST, one-shot)
POST /datasets/{vid}/agent/chat/stream  — same, but Server-Sent Events
POST /datasets/{vid}/agent/confirm      — apply pending write
POST /datasets/{vid}/agent/cancel       — drop pending write
"""
from __future__ import annotations

import json

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.actions.base import make_new_version
from app.agent import agent as agent_mod
from app.agent.graph_runner import stream_turn
from app.api._common import ensure_state
from app.services.pipeline import run_full


router = APIRouter(prefix="/datasets", tags=["agent"])


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None


class ConfirmRequest(BaseModel):
    thread_id: str


class CancelRequest(BaseModel):
    thread_id: str


class ChatResponse(BaseModel):
    kind: str  # "answer" | "read_result" | "write_pending" | "error"
    thread_id: str
    text: str
    result_repr: str | None = None
    code: str | None = None
    summary: str | None = None
    error: str | None = None
    # NEW — Plan→Execute→Verify graph trace для UI «как агент думал»
    plan_steps: list[str] | None = None
    exec_trace: list[str] | None = None
    verify_note: str | None = None


class ConfirmResponse(BaseModel):
    kind: str  # "ok" | "error"
    thread_id: str
    text: str
    new_version_id: str | None = None
    parent_version_id: str | None = None
    n_rows: int | None = None
    n_cols: int | None = None
    error: str | None = None


@router.post("/{version_id}/agent/chat", response_model=ChatResponse)
def post_chat(version_id: str, body: ChatRequest) -> ChatResponse:
    state = ensure_state(version_id)
    if not body.message or not body.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")
    resp = agent_mod.chat(state, body.message.strip(), thread_id=body.thread_id)
    return ChatResponse(
        kind=resp.kind,
        thread_id=resp.thread_id,
        text=resp.text,
        result_repr=resp.result_repr,
        code=resp.code,
        summary=resp.summary,
        error=resp.error,
        plan_steps=resp.plan_steps,
        exec_trace=resp.exec_trace,
        verify_note=resp.verify_note,
    )


@router.post("/{version_id}/agent/chat/stream")
def post_chat_stream(version_id: str, body: ChatRequest) -> StreamingResponse:
    """Server-Sent Events версия чата.

    Поток событий (одна строка `data: <json>\\n\\n` на каждое):
      - {type: "thread", thread_id}          — первый event, фронт сохраняет id
      - {type: "intent", intent}             — после classify_intent
      - {type: "plan", steps, ...}           — после planner (или после replan)
      - {type: "exec_step", intent_label, code, observation_repr, error}
                                             — на каждый sandbox-вызов
      - {type: "verify", verdict, reason, replan_hint}
                                             — после verify_read/verify_write
      - {type: "done", kind, payload}        — финальный event с обычным
                                               ChatResponse-like payload
    """
    ensure_state(version_id)
    if not body.message or not body.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    def event_source():
        try:
            for evt in stream_turn(
                version_id=version_id,
                message=body.message.strip(),
                thread_id=body.thread_id,
            ):
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
        except Exception as e:
            err = {"type": "done", "kind": "error",
                   "payload": {"text": f"stream failure: {e}", "error": "stream_failure"}}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering, если будет reverse-proxy
        },
    )


@router.post("/{version_id}/agent/confirm", response_model=ConfirmResponse)
def post_confirm(version_id: str, body: ConfirmRequest) -> ConfirmResponse:
    state = ensure_state(version_id)
    response, sb = agent_mod.confirm(state, body.thread_id)
    if response.kind == "error" or not sb or not sb.df_out_path:
        return ConfirmResponse(
            kind="error", thread_id=body.thread_id,
            text=response.text, error=response.error,
        )

    # Загружаем новый df из parquet, создаём версию + пересчёт метрик.
    try:
        df_new = pd.read_parquet(sb.df_out_path)
    except Exception as e:
        return ConfirmResponse(
            kind="error", thread_id=body.thread_id,
            text=f"не удалось прочитать df_out: {e}", error=str(e),
        )

    new_state = make_new_version(
        state,
        df_new,
        action_name="agent_pandas",
        params={"code": response.code or ""},
        extra_log={"agent_text": response.text, "rows": int(len(df_new))},
    )
    run_full(new_state)

    return ConfirmResponse(
        kind="ok",
        thread_id=body.thread_id,
        text=response.text,
        new_version_id=new_state.version_id,
        parent_version_id=state.version_id,
        n_rows=int(len(new_state.df)),
        n_cols=int(len(new_state.df.columns)),
    )


@router.post("/{version_id}/agent/cancel")
def post_cancel(version_id: str, body: CancelRequest) -> dict:
    ensure_state(version_id)
    cancelled = agent_mod.cancel_pending(body.thread_id)
    return {"cancelled": cancelled}
