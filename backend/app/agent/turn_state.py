"""State definitions for the Plan→Execute→Verify LangGraph agent.

`TurnState` — TypedDict, который LangGraph переносит между узлами. Каждый узел
возвращает delta (частичный dict), которая мерджится в общий state.

Поля-списки (`exec_steps`, `errors`) аннотированы редьюсером `operator.add` —
LangGraph будет конкатенировать их, а не перезаписывать. Все остальные поля
перезаписываются последним записавшим узлом (стандартное поведение).

Dataclasses внутри TurnState — структурированные значения, которые LangGraph
сериализует через MemorySaver как обычные Python-объекты (pickle-savvy).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from operator import add
from typing import Annotated, Any, Literal, TypedDict


# ---- structured values stored inside TurnState ----------------------------


@dataclass
class PlanStep:
    goal: str
    expected_intent_label: Literal["enrich", "final_read", "write"]


@dataclass
class Plan:
    steps: list[PlanStep]
    expected_output_type: Literal["scalar", "table", "mutated_df", "explanation"]
    success_criteria: str


@dataclass
class ExecStep:
    code: str
    intent_label: Literal["enrich", "final_read", "write", "done_no_code"]
    observation_repr: str | None
    observation_hypothesis: str
    error: str | None = None


@dataclass
class WriteProposal:
    code: str
    summary: str
    probe_df_out_path: str
    # shape совместим с тем, что читает services/diff.py:diff_metrics
    # (U1.n_rows / U1.n_features / U4.exact_count / U2.rows_with_any_missing,
    #  опционально B.balance.p_emp / B.balance.IR)
    probe_snapshot: dict[str, Any]


@dataclass
class VerifyReport:
    verdict: Literal["accept", "replan", "reject"]
    reason: str
    replan_hint: str | None = None


@dataclass
class TurnSummary:
    """Compact recap одного законченного turn-а, для thread-уровневого лога."""
    user_message: str
    plan_steps: list[str] = field(default_factory=list)
    n_exec_steps: int = 0
    verdict: str | None = None
    response_kind: str | None = None


# ---- TurnState (LangGraph channel container) ------------------------------


class TurnState(TypedDict, total=False):
    # ---- input ----
    user_message: str
    version_id: str
    # Полная история чата текстом — подаётся в classifier/planner. Сюда же
    # graph_runner перед invoke кладёт восстановленную историю.
    chat_history: list[dict]  # [{"role": "user"|"assistant", "text": str}, ...]

    # ---- classifier output ----
    intent: Literal["smalltalk", "read_query", "write_request", "mixed"]

    # ---- planner output ----
    plan: Plan

    # ---- execute_loop accumulators (list reducers — append, not overwrite) ----
    exec_steps: Annotated[list[ExecStep], add]
    sandbox_retries: int
    final_answer: str | None
    write_proposal: WriteProposal | None

    # ---- verifier output ----
    verify_report: VerifyReport
    replan_count: int

    # ---- error channel (also accumulating) ----
    errors: Annotated[list[str], add]

    # ---- respond output (consumed by graph_runner) ----
    response_kind: Literal["answer", "read_result", "write_pending", "error"]
    response_payload: dict[str, Any]
