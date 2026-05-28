"""Adapter between LangGraph (TurnState) and the existing agent public API.

`run_turn` — синхронная обёртка вокруг `GRAPH.invoke()`. Восстанавливает
короткий chat_history из checkpointer-snapshot-ов и возвращает AgentResponse,
совместимый со старым API.

`get_pending_write` / `clear_pending` — утилиты для confirm/cancel endpoints.

`stream_turn` — generator событий для будущего SSE; не используется в MVP.
"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Iterator, Literal

from app.agent.graph import GRAPH
from app.agent.turn_state import ExecStep, Plan, TurnState, VerifyReport, WriteProposal


# ---- public response dataclass (compat с прежним AgentResponse) ----------


@dataclass
class AgentResponse:
    kind: Literal["answer", "read_result", "write_pending", "error"]
    thread_id: str
    text: str
    result_repr: str | None = None
    code: str | None = None
    summary: str | None = None
    error: str | None = None
    # NEW — поверх старого API
    plan_steps: list[str] | None = None
    exec_trace: list[str] | None = None
    verify_note: str | None = None


# ---- helpers --------------------------------------------------------------


def _config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _restore_chat_history(thread_id: str, max_pairs: int = 4) -> list[dict]:
    """Walk checkpointer history, extract user/assistant pairs.

    LangGraph хранит снапшоты после каждого узла. Нам нужны турны верхнего
    уровня — `user_message` + `response_payload.text`. Берём снапшоты, у
    которых заполнен response_payload (terminal-снапшот турна).
    """
    pairs: list[dict] = []
    seen_messages: set[str] = set()
    try:
        history_iter = GRAPH.get_state_history(_config_for(thread_id))
    except Exception:
        return []

    # state_history идёт от свежих к старым; собираем pairs
    for snapshot in history_iter:
        values = snapshot.values or {}
        msg = values.get("user_message")
        payload = values.get("response_payload") or {}
        text = payload.get("text")
        if not msg or msg in seen_messages:
            continue
        if not text:
            # неоконченный/промежуточный снапшот этого турна
            continue
        seen_messages.add(msg)
        pairs.append({"role": "user", "text": msg})
        pairs.append({"role": "assistant", "text": str(text)})
        if len(pairs) >= max_pairs * 2:
            break

    # сейчас pairs в обратном порядке (свежие в начале); развернём
    pairs.reverse()
    return pairs


# ---- main entry point -----------------------------------------------------


def run_turn(
    *,
    version_id: str,
    message: str,
    thread_id: str | None = None,
) -> AgentResponse:
    """Process one user message through the LangGraph state machine."""
    from app.ai import llm_client  # local import — avoid cycle on cold start

    if not llm_client.is_configured():
        return AgentResponse(
            kind="error",
            thread_id=thread_id or "",
            text="LLM не сконфигурирован (нет OPENAI_API_KEY).",
            error="llm_not_configured",
        )

    tid = thread_id or uuid.uuid4().hex
    chat_history = _restore_chat_history(tid)

    initial: TurnState = {
        "user_message": message,
        "version_id": version_id,
        "chat_history": chat_history,
        "exec_steps": [],
        "errors": [],
        "sandbox_retries": 0,
        "replan_count": 0,
        "final_answer": None,
        "write_proposal": None,
    }  # type: ignore[typeddict-item]

    try:
        final_state = GRAPH.invoke(
            initial,
            config={**_config_for(tid), "recursion_limit": 25},
        )
    except Exception as e:
        return AgentResponse(
            kind="error",
            thread_id=tid,
            text=f"Graph execution failed: {e}",
            error="graph_failure",
        )

    kind = final_state.get("response_kind") or "error"
    payload: dict[str, Any] = final_state.get("response_payload") or {}

    return AgentResponse(
        kind=kind,  # type: ignore[arg-type]
        thread_id=tid,
        text=str(payload.get("text") or ""),
        result_repr=payload.get("result_repr"),
        code=payload.get("code"),
        summary=payload.get("summary"),
        error=payload.get("error"),
        plan_steps=payload.get("plan_steps"),
        exec_trace=payload.get("exec_trace"),
        verify_note=payload.get("verify_note"),
    )


# ---- pending write helpers (для confirm / cancel) -------------------------


def get_pending_write(thread_id: str) -> WriteProposal | None:
    """Return the last accepted WriteProposal for this thread, if any."""
    try:
        snapshot = GRAPH.get_state(_config_for(thread_id))
    except Exception:
        return None
    values = snapshot.values or {}
    if values.get("response_kind") != "write_pending":
        return None
    return values.get("write_proposal")


def clear_pending(thread_id: str) -> bool:
    """Clear the pending write from the latest checkpoint. Returns True if there was one."""
    proposal = get_pending_write(thread_id)
    if not proposal:
        return False
    try:
        GRAPH.update_state(
            _config_for(thread_id),
            {
                "write_proposal": None,
                "response_kind": "answer",
                "response_payload": {"text": "Операция отменена."},
            },
        )
        return True
    except Exception:
        return False


# ---- streaming events -----------------------------------------------------


def _dataclass_to_dict(obj: Any) -> Any:
    """Recursively serialize dataclasses + lists into JSON-safe dicts."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, list):
        return [_dataclass_to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _dataclass_to_dict(v) for k, v in obj.items()}
    return obj


def _event_from_node(node_name: str, delta: dict) -> dict | None:
    """Translate a LangGraph node-update chunk into a typed UI event.

    Returns None for chunks that have no user-facing meaning.
    """
    if node_name == "classify_intent":
        return {
            "type": "intent",
            "intent": delta.get("intent"),
        }

    if node_name == "planner":
        plan: Plan | None = delta.get("plan")
        if not plan:
            return None
        return {
            "type": "plan",
            "steps": [
                {"goal": s.goal, "expected_intent_label": s.expected_intent_label}
                for s in plan.steps
            ],
            "expected_output_type": plan.expected_output_type,
            "success_criteria": plan.success_criteria,
            "replan_count": delta.get("replan_count", 0),
        }

    if node_name == "execute":
        steps = delta.get("exec_steps") or []
        if not steps:
            return None
        last: ExecStep = steps[-1]
        return {
            "type": "exec_step",
            "intent_label": last.intent_label,
            "code": last.code,
            "observation_repr": last.observation_repr,
            "observation_hypothesis": last.observation_hypothesis,
            "error": last.error,
        }

    if node_name == "verify":
        report: VerifyReport | None = delta.get("verify_report")
        if not report:
            return None
        return {
            "type": "verify",
            "verdict": report.verdict,
            "reason": report.reason,
            "replan_hint": report.replan_hint,
        }

    if node_name == "respond":
        kind = delta.get("response_kind")
        payload = delta.get("response_payload") or {}
        return {
            "type": "done",
            "kind": kind,
            "payload": _dataclass_to_dict(payload),
        }

    return None


def stream_turn(
    *,
    version_id: str,
    message: str,
    thread_id: str | None = None,
) -> Iterator[dict]:
    """Yield typed events for SSE — каждый event ровно про один узел графа.

    Первый event — `{type: "thread", thread_id}`. Затем по событию на каждый
    завершившийся узел (intent → plan → exec_step+ → verify → done).
    """
    from app.ai import llm_client  # local import — avoid cold-start cycle

    tid = thread_id or uuid.uuid4().hex
    yield {"type": "thread", "thread_id": tid}

    if not llm_client.is_configured():
        yield {
            "type": "done",
            "kind": "error",
            "payload": {
                "text": "LLM не сконфигурирован (нет OPENAI_API_KEY).",
                "error": "llm_not_configured",
            },
        }
        return

    chat_history = _restore_chat_history(tid)

    initial: TurnState = {
        "user_message": message,
        "version_id": version_id,
        "chat_history": chat_history,
        "exec_steps": [],
        "errors": [],
        "sandbox_retries": 0,
        "replan_count": 0,
        "final_answer": None,
        "write_proposal": None,
    }  # type: ignore[typeddict-item]

    try:
        for chunk in GRAPH.stream(
            initial,
            config={**_config_for(tid), "recursion_limit": 25},
            stream_mode="updates",
        ):
            # chunk shape: {node_name: state_delta_dict}
            for node_name, delta in chunk.items():
                evt = _event_from_node(node_name, delta or {})
                if evt is not None:
                    yield evt
    except Exception as e:
        yield {
            "type": "done",
            "kind": "error",
            "payload": {
                "text": f"Graph execution failed: {e}",
                "error": "graph_failure",
            },
        }
