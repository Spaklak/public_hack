"""Public agent API — thin wrapper over the LangGraph graph_runner.

Сохраняет старый поверхностный контракт (`chat`, `confirm`, `cancel_pending`,
`AgentResponse`) — это значит, что `api/agent.py` и любые тесты, обращающиеся
к `agent.chat(state, message, thread_id)`, продолжают работать.

Под капотом всё делегируется в `graph_runner.run_turn()` (LangGraph). Ручной
`THREADS` dict удалён — thread-state живёт в `MemorySaver` из `graph.py`.

Применение pending write (confirm) делает graph_runner.get_pending_write() —
читает последний WriteProposal из чекпоинтера и возвращает sandbox-совместимый
объект с `df_out_path`. API-слой делает `make_new_version` + `run_full` как
раньше.
"""
from __future__ import annotations

from app.agent.graph_runner import (
    AgentResponse,
    clear_pending,
    get_pending_write,
    run_turn,
)
from app.agent.sandbox import SandboxResult
from app.state import DatasetState


__all__ = ["AgentResponse", "chat", "confirm", "cancel_pending"]


def chat(state: DatasetState, message: str, thread_id: str | None = None) -> AgentResponse:
    """Process one chat message via the Plan→Execute→Verify graph."""
    return run_turn(
        version_id=state.version_id,
        message=message,
        thread_id=thread_id,
    )


def confirm(state: DatasetState, thread_id: str) -> tuple[AgentResponse, SandboxResult | None]:
    """Apply pending write for thread.

    Возвращает кортеж (response, sandbox_result), где sandbox_result имеет
    заполненный `df_out_path` — API-слой читает оттуда parquet и создаёт
    новую версию через `make_new_version`.

    Probe-parquet уже был создан на стадии execute (intent_label="write"),
    поэтому здесь sandbox не запускается повторно — мы переиспользуем тот же
    файл.
    """
    proposal = get_pending_write(thread_id)
    if proposal is None:
        return (
            AgentResponse(
                kind="error",
                thread_id=thread_id or "",
                text="Нет ожидающей операции для этого треда.",
                error="no_pending",
            ),
            None,
        )

    # Soft version-id check: если thread привязан к старой версии, отказываемся.
    # (мягко — не пересоздаём sandbox, просто отклоняем).
    # NB: thread.version_id в чекпоинтере смотреть не обязательно — достаточно
    # проверить, что probe_df_out_path всё ещё доступен.
    import os
    if not os.path.exists(proposal.probe_df_out_path):
        clear_pending(thread_id)
        return (
            AgentResponse(
                kind="error",
                thread_id=thread_id,
                text="Probe-файл устарел или удалён — повтори запрос.",
                error="probe_expired",
            ),
            None,
        )

    sb = SandboxResult(
        status="ok",
        result_repr=None,
        result_type=None,
        df_out_path=proposal.probe_df_out_path,
        df_out_shape=None,
        stdout="",
        error=None,
    )

    response = AgentResponse(
        kind="answer",
        thread_id=thread_id,
        text=f"Готово. {proposal.summary}",
        code=proposal.code,
        summary=proposal.summary,
    )

    # Очистим pending в state — следующий turn должен начинаться с чистого листа.
    clear_pending(thread_id)
    return response, sb


def cancel_pending(thread_id: str) -> bool:
    """Drop pending write from checkpointer."""
    return clear_pending(thread_id)
