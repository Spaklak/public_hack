"""Build a compact textual description of the current dataset state for the LLM.

Цель — минимально достаточный контекст, чтобы LLM мог писать осмысленный
pandas-код и отвечать на вопросы о датасете без отдельных «исследовательских»
вызовов на каждое сообщение. Всё, что в state.metrics/state.df, упаковано
в один абзац schema + краткие сводки по метрикам.
"""
from __future__ import annotations

import json

import pandas as pd

from app.state import DatasetState


MAX_HEAD_ROWS = 5
MAX_TOP_MI = 5


def build_compact_action_log(state: DatasetState, n: int = 5) -> str:
    """One-line summary of last N action_log entries.

    Используется планировщиком, чтобы видеть, что уже сделано в этой версии
    датасета — это решает проблему «agent не знает контекста предыдущих
    действий из roadmap или UI».
    """
    log = state.action_log or []
    if not log:
        return "(пока нет применённых действий)"

    recent = log[-n:]
    lines: list[str] = []
    for i, entry in enumerate(recent, 1):
        if not isinstance(entry, dict):
            continue
        name = entry.get("action_name") or "?"
        params = entry.get("params") or {}
        # компактное представление params без перегруза
        try:
            params_str = json.dumps(params, ensure_ascii=False)
        except Exception:
            params_str = str(params)
        if len(params_str) > 120:
            params_str = params_str[:117] + "..."
        lines.append(f"  {i}. {name}({params_str})")
    return "\n".join(lines) if lines else "(пусто)"


def build_context(state: DatasetState) -> str:
    df = state.df
    metrics = state.metrics or {}
    u1 = metrics.get("U1") or {}
    u2 = metrics.get("U2") or {}
    u5 = metrics.get("U5") or {}
    u8 = metrics.get("U8") or {}
    balance = metrics.get("B.balance") or {}
    mi = metrics.get("B.mutual_info") or {}

    parts: list[str] = []

    # 1. Базовая структура.
    n_rows = int(u1.get("n_rows", len(df)))
    n_cols = int(u1.get("n_columns_total", len(df.columns)))
    parts.append(f"Размер: {n_rows} строк × {n_cols} колонок.")
    if state.label_column:
        parts.append(f"Целевая переменная (label): `{state.label_column}`.")
    if state.ignore_columns:
        parts.append(f"Игнорируемые колонки (soft-drop): {', '.join('`'+c+'`' for c in state.ignore_columns)}.")

    # 2. Схема — имя, dtype, признак типа.
    schema_lines = ["Схема:"]
    for col in df.columns:
        dt = str(df[col].dtype)
        try:
            n_unique = int(df[col].nunique(dropna=True))
        except Exception:
            n_unique = -1
        n_missing = int(df[col].isna().sum())
        flag = ""
        if col == state.label_column:
            flag = " [label]"
        elif col in (state.ignore_columns or []):
            flag = " [ignored]"
        schema_lines.append(
            f"  - `{col}`: dtype={dt}, unique={n_unique}, missing={n_missing}{flag}"
        )
    parts.append("\n".join(schema_lines))

    # 3. Head.
    try:
        head_text = df.head(MAX_HEAD_ROWS).to_string()
        parts.append(f"Первые {MAX_HEAD_ROWS} строк:\n{head_text}")
    except Exception:
        pass

    # 4. Пропуски (U2).
    if u2.get("columns"):
        bad = [c for c in u2["columns"] if (c.get("missing_pct") or 0) > 0]
        if bad:
            top = sorted(bad, key=lambda c: -(c.get("missing_pct") or 0))[:5]
            line = ", ".join(f"`{c['name']}`={c['missing_pct']*100:.1f}%" for c in top)
            parts.append(f"Топ колонок с пропусками: {line}.")
        else:
            parts.append("Пропусков нет.")

    # 5. Качество (U5).
    if "mean" in u5:
        parts.append(
            f"Качество строк (U5): среднее={u5['mean']}, p10={u5.get('p10')}, "
            f"<0.5: {u5.get('below_05', 0)} строк."
        )

    # 6. Выбросы (U8).
    if u8.get("columns"):
        with_out = [
            (c, info) for c, info in u8["columns"].items()
            if (info.get("n_total") or 0) > 0
        ]
        if with_out:
            with_out.sort(key=lambda kv: -(kv[1].get("n_total") or 0))
            top = with_out[:5]
            line = ", ".join(f"`{c}`={info['n_total']}" for c, info in top)
            parts.append(f"Колонки с IQR-выбросами (топ): {line}.")
        else:
            parts.append("IQR-выбросов нет.")

    # 7. Баланс классов (B.balance).
    if balance.get("class_counts"):
        counts = balance["class_counts"]
        # counts может быть dict или list of dicts; защитимся
        if isinstance(counts, dict):
            line = ", ".join(f"`{k}`={v}" for k, v in counts.items())
        else:
            line = str(counts)
        parts.append(f"Баланс классов: {line}.")

    # 8. MI top-5 (B.mutual_info) — самые информативные признаки.
    if mi.get("scores_normalized"):
        items = sorted(mi["scores_normalized"].items(), key=lambda kv: -kv[1])
        top = items[:MAX_TOP_MI]
        line = ", ".join(f"`{c}`={v:.3f}" for c, v in top)
        parts.append(f"Топ-{MAX_TOP_MI} признаков по MI (нормировано на H(y)): {line}.")

    return "\n\n".join(parts)
