"""Five graph nodes for the Plan→Execute→Verify agent.

Каждая функция — pure (state) -> dict-delta. Внутри делает максимум ОДИН вызов
LLM. Sandbox-вызов делается только внутри execute_node. Хранилище DatasetState
(`app.state.STORE`) достаётся через helper `_get_dataset_state`.

Парсер `_parse_llm_json` локален модулю — это копия проверенной логики из
старого agent.py с тремя фолбэками (direct → fenced → balanced braces).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, replace
from typing import Any

import pandas as pd

from app.agent.context import build_compact_action_log, build_context
from app.agent.prompts import (
    CLASSIFIER_SYSTEM,
    EXECUTOR_SYSTEM,
    PLANNER_SYSTEM,
    VERIFIER_READ_SYSTEM,
    VERIFIER_WRITE_SYSTEM,
)
from app.agent.sandbox import SandboxResult, execute as sandbox_execute
from app.agent.turn_state import (
    ExecStep,
    Plan,
    PlanStep,
    TurnState,
    VerifyReport,
    WriteProposal,
)
from app.agent.verify_helpers import hard_reject_reason, quick_probe_snapshot
from app.ai import llm_client
from app.services.diff import diff_metrics
from app.state import STORE, DatasetState


# ---- shared helpers --------------------------------------------------------


def _get_dataset_state(state: TurnState) -> DatasetState | None:
    vid = state.get("version_id")
    if not vid:
        return None
    return STORE.get(vid)


def _parse_llm_json(text: str) -> dict:
    """Three-fallback JSON parser. Raises ValueError on total failure."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"LLM returned non-JSON: {text[:300]!r}")


def _llm_json(system: str, user: str, *, max_tokens: int = 1500, temperature: float = 0.2) -> dict | None:
    """Single LLM call + parse. Returns None on failure (caller handles fallback)."""
    res = llm_client.chat(system=system, user=user, max_tokens=max_tokens, temperature=temperature)
    if res.status != "ok":
        return None
    try:
        return _parse_llm_json(res.text)
    except ValueError:
        # one retry with stricter instruction
        res2 = llm_client.chat(
            system=system,
            user=user + "\n\nВажно: верни СТРОГО один валидный JSON-объект, без markdown.",
            max_tokens=max_tokens,
            temperature=0,
        )
        if res2.status != "ok":
            return None
        try:
            return _parse_llm_json(res2.text)
        except ValueError:
            return None


def _format_history(history: list[dict] | None, max_turns: int = 4) -> str:
    if not history:
        return "(пустая история)"
    recent = history[-max_turns:]
    return "\n".join(f"{t['role']}: {t['text']}" for t in recent)


def _format_exec_steps(steps: list[ExecStep], full_last_n: int = 3) -> str:
    """Format exec history: last N steps with full obs, older as one-liners."""
    if not steps:
        return "(шагов пока нет)"
    lines: list[str] = []
    n = len(steps)
    for i, step in enumerate(steps):
        label = step.intent_label
        if i >= n - full_last_n:
            obs = (step.observation_repr or "—")[:1200]
            err = f" ERROR: {step.error}" if step.error else ""
            lines.append(
                f"[{i+1}] {label}: {step.observation_hypothesis}\n"
                f"    code: {step.code[:200]}\n"
                f"    obs:  {obs}{err}"
            )
        else:
            short = (step.observation_repr or step.error or "—")[:80]
            lines.append(f"[{i+1}] {label}: {short}")
    return "\n".join(lines)


# ---- 1. classify_intent ----------------------------------------------------


def classify_intent_node(state: TurnState) -> dict[str, Any]:
    ds = _get_dataset_state(state)
    schema_header = (
        ", ".join(f"`{c}`" for c in (ds.df.columns if ds is not None else []))
        if ds is not None
        else "(нет состояния)"
    )

    user = (
        f"Колонки датасета: {schema_header}\n\n"
        f"История диалога:\n{_format_history(state.get('chat_history'))}\n\n"
        f"Сообщение пользователя:\n{state['user_message']}"
    )

    payload = _llm_json(CLASSIFIER_SYSTEM, user, max_tokens=200, temperature=0)
    if not payload:
        return {"intent": "read_query"}  # safe default

    intent = (payload.get("intent") or "").lower().strip()
    if intent not in ("smalltalk", "read_query", "write_request", "mixed"):
        intent = "read_query"
    return {"intent": intent}


# ---- 2. plan ---------------------------------------------------------------


def _coerce_plan(payload: dict, fallback_message: str) -> Plan:
    raw_steps = payload.get("steps") or []
    steps: list[PlanStep] = []
    for s in raw_steps[:5]:
        if not isinstance(s, dict):
            continue
        goal = str(s.get("goal") or "").strip()
        if not goal:
            continue
        lbl = (s.get("expected_intent_label") or "enrich").lower()
        if lbl not in ("enrich", "final_read", "write"):
            lbl = "enrich"
        steps.append(PlanStep(goal=goal, expected_intent_label=lbl))  # type: ignore[arg-type]
    if not steps:
        steps = [PlanStep(goal=fallback_message, expected_intent_label="final_read")]

    out_type = (payload.get("expected_output_type") or "scalar").lower()
    if out_type not in ("scalar", "table", "mutated_df", "explanation"):
        out_type = "scalar"

    return Plan(
        steps=steps,
        expected_output_type=out_type,  # type: ignore[arg-type]
        success_criteria=str(payload.get("success_criteria") or "").strip(),
    )


def plan_node(state: TurnState) -> dict[str, Any]:
    ds = _get_dataset_state(state)
    if ds is None:
        # Degenerate path — no dataset, but planner is invoked. Single-step plan.
        deg = Plan(
            steps=[PlanStep(goal=state["user_message"], expected_intent_label="final_read")],
            expected_output_type="explanation",
            success_criteria="",
        )
        return {"plan": deg, "replan_count": state.get("replan_count", 0)}

    ctx = build_context(ds)
    action_log = build_compact_action_log(ds, n=5)
    history = _format_history(state.get("chat_history"))

    prev_verify = state.get("verify_report")
    replan_block = ""
    if prev_verify and prev_verify.verdict == "replan":
        hint = prev_verify.replan_hint or prev_verify.reason
        replan_block = f"\n\n!!! Это re-plan. Подсказка от верификатора:\n{hint}\n"

    user = (
        f"Контекст датасета:\n{ctx}\n\n"
        f"Уже применённые действия:\n{action_log}\n\n"
        f"История диалога:\n{history}\n\n"
        f"Сообщение пользователя:\n{state['user_message']}"
        f"{replan_block}"
    )

    payload = _llm_json(PLANNER_SYSTEM, user, max_tokens=1200, temperature=0.2)
    if not payload:
        # degenerate plan
        plan = Plan(
            steps=[PlanStep(goal=state["user_message"], expected_intent_label="final_read")],
            expected_output_type="scalar",
            success_criteria="",
        )
    else:
        plan = _coerce_plan(payload, state["user_message"])

    return {
        "plan": plan,
        "replan_count": state.get("replan_count", 0) + (1 if prev_verify is not None else 0),
        # сбрасываем накопители при replan — новый план идёт «с чистого листа»
        "exec_steps": [],
        "sandbox_retries": 0,
        "final_answer": None,
        "write_proposal": None,
    }


# ---- 3. execute ------------------------------------------------------------


def _plan_to_text(plan: Plan) -> str:
    lines = [f"Цель: {plan.success_criteria}" if plan.success_criteria else ""]
    for i, s in enumerate(plan.steps, 1):
        lines.append(f"  {i}. ({s.expected_intent_label}) {s.goal}")
    return "\n".join(line for line in lines if line)


def _slim_dataset_block(ds: DatasetState, full: bool) -> str:
    """Step-1: schema + 3 head rows. Step-2+: только список колонок."""
    df = ds.df
    cols = list(df.columns)
    if not full:
        return f"Колонки: {', '.join('`'+c+'`' for c in cols)}"

    schema_lines = ["Схема:"]
    for col in cols:
        dt = str(df[col].dtype)
        flag = ""
        if col == ds.label_column:
            flag = " [label]"
        elif col in (ds.ignore_columns or []):
            flag = " [ignored]"
        schema_lines.append(f"  - `{col}`: dtype={dt}{flag}")
    try:
        head_text = df.head(3).to_string()
    except Exception:
        head_text = "(head недоступен)"
    return "\n".join(schema_lines) + f"\n\nПервые 3 строки:\n{head_text}"


def execute_node(state: TurnState) -> dict[str, Any]:
    ds = _get_dataset_state(state)
    if ds is None:
        return {"errors": ["dataset state not found"]}

    plan = state["plan"]
    exec_steps_so_far: list[ExecStep] = list(state.get("exec_steps") or [])
    is_first = len(exec_steps_so_far) == 0

    dataset_block = _slim_dataset_block(ds, full=is_first)
    history_block = _format_exec_steps(exec_steps_so_far)

    user = (
        f"План:\n{_plan_to_text(plan)}\n\n"
        f"Датасет:\n{dataset_block}\n\n"
        f"Уже сделано шагов:\n{history_block}\n\n"
        "Какой шаг делать дальше? Верни один JSON."
    )

    payload = _llm_json(EXECUTOR_SYSTEM, user, max_tokens=1500, temperature=0.2)
    if not payload:
        # parse failure — treat as terminal error
        step = ExecStep(
            code="",
            intent_label="done_no_code",
            observation_repr=None,
            observation_hypothesis="",
            error="executor returned invalid JSON",
        )
        return {
            "exec_steps": [step],
            "errors": ["executor: invalid JSON response"],
        }

    intent_label = (payload.get("intent_label") or "").lower()
    if intent_label not in ("enrich", "final_read", "write", "done_no_code"):
        intent_label = "done_no_code"

    code = str(payload.get("code") or "").strip()
    hypothesis = str(payload.get("observation_hypothesis") or "").strip()
    final_answer = str(payload.get("final_answer") or "").strip() or None
    write_summary = str(payload.get("write_summary") or "").strip()

    # ---- done_no_code: без sandbox, сразу к verify ----
    if intent_label == "done_no_code":
        step = ExecStep(
            code="",
            intent_label="done_no_code",
            observation_repr=None,
            observation_hypothesis=hypothesis,
        )
        return {
            "exec_steps": [step],
            "final_answer": final_answer or "",
        }

    # ---- sandbox-исполнение для enrich/final_read/write ----
    if not code:
        # пустой код в read/write — это сбой формата
        step = ExecStep(
            code="",
            intent_label=intent_label,  # type: ignore[arg-type]
            observation_repr=None,
            observation_hypothesis=hypothesis,
            error="executor returned empty code",
        )
        return {
            "exec_steps": [step],
            "sandbox_retries": state.get("sandbox_retries", 0) + 1,
        }

    sb: SandboxResult = sandbox_execute(input_parquet=ds.parquet_path, code=code)

    if sb.status != "ok":
        step = ExecStep(
            code=code,
            intent_label=intent_label,  # type: ignore[arg-type]
            observation_repr=None,
            observation_hypothesis=hypothesis,
            error=sb.error or "sandbox failed",
        )
        # reflexion — увеличиваем retry, цикл попробует ещё раз
        return {
            "exec_steps": [step],
            "sandbox_retries": state.get("sandbox_retries", 0) + 1,
        }

    # успешный sandbox-вызов — сбрасываем retry-счётчик
    step = ExecStep(
        code=code,
        intent_label=intent_label,  # type: ignore[arg-type]
        observation_repr=sb.result_repr,
        observation_hypothesis=hypothesis,
    )

    delta: dict[str, Any] = {
        "exec_steps": [step],
        "sandbox_retries": 0,
    }

    if intent_label == "final_read":
        delta["final_answer"] = final_answer or sb.result_repr or ""
    elif intent_label == "write":
        # Build a write_proposal с probe-парquet и quick snapshot.
        if not sb.df_out_path:
            # модель пометила write, но кода не сгенерировала df_out
            step = ExecStep(
                code=code,
                intent_label="write",
                observation_repr=sb.result_repr,
                observation_hypothesis=hypothesis,
                error="write must assign df_out, none produced",
            )
            return {
                "exec_steps": [step],
                "sandbox_retries": state.get("sandbox_retries", 0) + 1,
            }
        try:
            probe_df = pd.read_parquet(sb.df_out_path)
            snapshot = quick_probe_snapshot(probe_df, ds.label_column)
        except Exception as e:
            return {
                "exec_steps": [step],
                "errors": [f"probe parquet load failed: {e}"],
                "sandbox_retries": state.get("sandbox_retries", 0) + 1,
            }

        delta["write_proposal"] = WriteProposal(
            code=code,
            summary=write_summary or hypothesis or "Изменение датасета.",
            probe_df_out_path=sb.df_out_path,
            probe_snapshot=snapshot,
        )

    return delta


# ---- 4. verify -------------------------------------------------------------


def _verdict_payload_to_report(payload: dict) -> VerifyReport:
    verdict = (payload.get("verdict") or "accept").lower()
    if verdict not in ("accept", "replan", "reject"):
        verdict = "accept"
    return VerifyReport(
        verdict=verdict,  # type: ignore[arg-type]
        reason=str(payload.get("reason") or ""),
        replan_hint=str(payload.get("replan_hint") or "") or None,
    )


def _verify_write(state: TurnState, ds: DatasetState) -> VerifyReport:
    proposal: WriteProposal = state["write_proposal"]  # type: ignore[assignment]

    # 1. Hard-reject без LLM.
    hard_reason = hard_reject_reason(
        probe_snapshot=proposal.probe_snapshot,
        state_label_column=ds.label_column,
        state_metrics=ds.metrics,
    )
    if hard_reason:
        return VerifyReport(verdict="reject", reason=hard_reason)

    # 2. LLM-verifier с diff_metrics.
    try:
        diff = diff_metrics(ds.metrics, proposal.probe_snapshot)
    except Exception as e:
        return VerifyReport(
            verdict="replan",
            reason=f"diff_metrics failed: {e}",
            replan_hint="попробуй другой подход к мутации",
        )

    plan = state["plan"]
    user = (
        f"План:\n{_plan_to_text(plan)}\n\n"
        f"Что собирается сделать агент:\n{proposal.summary}\n\n"
        f"Diff метрик (before/after на probe):\n"
        f"```json\n{json.dumps(diff, ensure_ascii=False, indent=2)}\n```"
    )

    payload = _llm_json(VERIFIER_WRITE_SYSTEM, user, max_tokens=400, temperature=0)
    if not payload:
        # consrvative: на write LLM-fail → replan один раз, затем reject
        if state.get("replan_count", 0) >= 1:
            return VerifyReport(verdict="reject", reason="verifier LLM failed twice")
        return VerifyReport(
            verdict="replan",
            reason="verifier LLM failed",
            replan_hint="попробуй переформулировать write",
        )

    return _verdict_payload_to_report(payload)


def _verify_read(state: TurnState, ds: DatasetState) -> VerifyReport:
    plan = state["plan"]
    final_answer = state.get("final_answer") or ""
    steps: list[ExecStep] = list(state.get("exec_steps") or [])

    # Compact one-line summary of observations.
    obs_lines = []
    for i, s in enumerate(steps, 1):
        label = s.intent_label
        obs = (s.observation_repr or s.error or "—").replace("\n", " ")[:160]
        obs_lines.append(f"  [{i}] {label}: {obs}")
    obs_block = "\n".join(obs_lines) if obs_lines else "(шагов не было)"

    user = (
        f"План:\n{_plan_to_text(plan)}\n\n"
        f"Что наблюдалось в шагах:\n{obs_block}\n\n"
        f"Финальный ответ пользователю:\n{final_answer}"
    )

    # Если final_answer пустой и шагов с observations нет — это ошибка исполнения.
    if not final_answer.strip() and not any(s.observation_repr for s in steps):
        return VerifyReport(
            verdict="reject",
            reason="агент не смог сформулировать ответ — нет observations и нет final_answer",
        )

    payload = _llm_json(VERIFIER_READ_SYSTEM, user, max_tokens=400, temperature=0)
    if not payload:
        # graceful default for read
        return VerifyReport(verdict="accept", reason="verifier LLM failed; default accept")

    return _verdict_payload_to_report(payload)


def verify_node(state: TurnState) -> dict[str, Any]:
    ds = _get_dataset_state(state)
    if ds is None:
        return {
            "verify_report": VerifyReport(
                verdict="reject", reason="dataset state not found"
            )
        }

    if state.get("write_proposal") is not None:
        report = _verify_write(state, ds)
    else:
        report = _verify_read(state, ds)

    # Replan guard: если уже 1 раз replan-ились — downgrade.
    if report.verdict == "replan" and state.get("replan_count", 0) >= 1:
        if state.get("write_proposal") is not None:
            report = replace(
                report,
                verdict="reject",
                reason=f"({report.reason}) — replan-budget исчерпан, write отклонён",
            )
        else:
            report = replace(
                report,
                verdict="accept",
                reason=f"({report.reason}) — replan-budget исчерпан, отдаём ответ как есть",
            )

    return {"verify_report": report}


# ---- 5. respond ------------------------------------------------------------


def _exec_trace(steps: list[ExecStep]) -> list[str]:
    """User-visible trace lines for UI."""
    icons = {
        "enrich": "🔍",
        "final_read": "📊",
        "write": "📝",
        "done_no_code": "💬",
    }
    lines: list[str] = []
    for s in steps:
        icon = icons.get(s.intent_label, "•")
        if s.error:
            lines.append(f"{icon} {s.intent_label}: ERROR — {s.error[:80]}")
        else:
            obs = (s.observation_repr or s.observation_hypothesis or "").replace("\n", " ")[:120]
            lines.append(f"{icon} {s.intent_label}: {obs}")
    return lines


def respond_node(state: TurnState) -> dict[str, Any]:
    intent = state.get("intent")
    errors = state.get("errors") or []
    final_answer = state.get("final_answer")
    write_proposal: WriteProposal | None = state.get("write_proposal")
    verify_report: VerifyReport | None = state.get("verify_report")
    plan = state.get("plan")
    exec_steps: list[ExecStep] = list(state.get("exec_steps") or [])

    plan_steps_text = (
        [s.goal for s in plan.steps] if plan else None
    )
    exec_trace = _exec_trace(exec_steps) if exec_steps else None
    verify_note = verify_report.reason if verify_report else None

    # 1. smalltalk → ответ от classifier-уровня. Здесь нет отдельного LLM-вызова,
    #    клиент покажет generic-приглашение. (Можно расширить позже.)
    if intent == "smalltalk":
        return {
            "response_kind": "answer",
            "response_payload": {
                "text": "Это вопрос общего характера — я отвечу без обращения к датасету. "
                        "Уточни, что именно тебе важно посчитать, и я составлю план.",
            },
        }

    # 2. Verifier reject → error.
    if verify_report is not None and verify_report.verdict == "reject":
        return {
            "response_kind": "error",
            "response_payload": {
                "text": verify_report.reason or "Верификатор отклонил результат.",
                "error": "verifier_reject",
                "plan_steps": plan_steps_text,
                "exec_trace": exec_trace,
                "verify_note": verify_note,
            },
        }

    # 3. Sandbox/parse fatal errors без результата.
    if errors and not final_answer and not write_proposal:
        return {
            "response_kind": "error",
            "response_payload": {
                "text": errors[-1],
                "error": "execution_failure",
                "plan_steps": plan_steps_text,
                "exec_trace": exec_trace,
                "verify_note": verify_note,
            },
        }

    # 4. write_pending (accepted by verifier).
    if write_proposal is not None:
        return {
            "response_kind": "write_pending",
            "response_payload": {
                "text": write_proposal.summary,
                "code": write_proposal.code,
                "summary": write_proposal.summary,
                "plan_steps": plan_steps_text,
                "exec_trace": exec_trace,
                "verify_note": verify_note,
            },
        }

    # 5. read_result (accepted).
    last_repr = next(
        (s.observation_repr for s in reversed(exec_steps) if s.observation_repr),
        None,
    )
    last_code = next(
        (s.code for s in reversed(exec_steps) if s.code),
        None,
    )
    return {
        "response_kind": "read_result",
        "response_payload": {
            "text": final_answer or "",
            "result_repr": last_repr,
            "code": last_code,
            "plan_steps": plan_steps_text,
            "exec_trace": exec_trace,
            "verify_note": verify_note,
        },
    }
