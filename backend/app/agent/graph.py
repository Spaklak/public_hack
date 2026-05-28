"""LangGraph build + compile for the Plan→Execute→Verify agent.

Граф собирается один раз на импорт модуля и переиспользуется во всех вызовах
`graph_runner.run_turn`. Persistence — `MemorySaver` (in-memory).
Апгрейд до SqliteSaver/PostgresSaver — изменение одной строки.
"""
from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    classify_intent_node,
    execute_node,
    plan_node,
    respond_node,
    verify_node,
)
from app.agent.routing import (
    route_after_classify,
    route_after_execute,
    route_after_verify,
)
from app.agent.turn_state import TurnState


def _build_graph() -> Any:
    builder = StateGraph(TurnState)

    builder.add_node("classify_intent", classify_intent_node)
    builder.add_node("planner", plan_node)
    builder.add_node("execute", execute_node)
    builder.add_node("verify", verify_node)
    builder.add_node("respond", respond_node)

    builder.add_edge(START, "classify_intent")

    builder.add_conditional_edges(
        "classify_intent",
        route_after_classify,
        {"planner": "planner", "respond": "respond"},
    )
    builder.add_edge("planner", "execute")
    builder.add_conditional_edges(
        "execute",
        route_after_execute,
        {"execute": "execute", "verify": "verify"},
    )
    builder.add_conditional_edges(
        "verify",
        route_after_verify,
        {"planner": "planner", "respond": "respond"},
    )
    builder.add_edge("respond", END)

    return builder


CHECKPOINTER = MemorySaver()
_BUILDER = _build_graph()
GRAPH = _BUILDER.compile(checkpointer=CHECKPOINTER)


# ---- visualization helpers (для демо жюри) --------------------------------


def visualize_mermaid() -> str:
    """Return the graph as Mermaid markup. Inline into docs/README."""
    return GRAPH.get_graph().draw_mermaid()


def visualize_png(path: str) -> None:
    """Render the graph as PNG. Requires graphviz / pyppeteer depending on
    LangGraph's renderer. Best-effort — may raise on minimal installs.
    """
    GRAPH.get_graph().draw_mermaid_png(output_file_path=path)
