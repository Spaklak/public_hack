"""Conditional routing functions for the LangGraph state machine.

Каждая — pure-функция `(state) -> str`, возвращающая ключ из mapping-а в
`add_conditional_edges`.
"""
from __future__ import annotations

from typing import Literal

from app.agent.turn_state import TurnState


MAX_EXEC_STEPS = 6
MAX_SANDBOX_RETRIES = 2
MAX_REPLAN = 1


def route_after_classify(state: TurnState) -> Literal["planner", "respond"]:
    """smalltalk → сразу к respond; всё остальное — через planner."""
    return "respond" if state.get("intent") == "smalltalk" else "planner"


def route_after_execute(state: TurnState) -> Literal["execute", "verify"]:
    """Self-loop, пока executor не закончил, не упёрся в кап или не сбойнул дважды."""
    exec_steps = state.get("exec_steps") or []

    # 1. Превысили cap по числу шагов — форс-выход.
    if len(exec_steps) >= MAX_EXEC_STEPS:
        return "verify"

    # 2. Sandbox упал дважды подряд — выходим.
    if state.get("sandbox_retries", 0) >= MAX_SANDBOX_RETRIES:
        return "verify"

    # 3. Последний шаг — терминальный intent_label.
    if exec_steps:
        last = exec_steps[-1]
        if last.intent_label in ("final_read", "write", "done_no_code"):
            return "verify"

    # 4. Final answer / write_proposal уже выставлены (страховка).
    if state.get("final_answer") or state.get("write_proposal"):
        return "verify"

    return "execute"


def route_after_verify(state: TurnState) -> Literal["planner", "respond"]:
    """replan допустим один раз; всё остальное — на respond."""
    vr = state.get("verify_report")
    if not vr:
        return "respond"

    if vr.verdict == "replan" and state.get("replan_count", 0) < MAX_REPLAN:
        return "planner"

    return "respond"
