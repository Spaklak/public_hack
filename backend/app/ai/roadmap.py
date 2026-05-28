"""LLM-generated roadmap — пошаговый план улучшения готовности датасета.

Возвращает два блока шагов:
  ui_steps     — действия через зарегистрированные actions (одним кликом по UI)
  manual_steps — действия через pandas-агента или ручной feature-engineering

Источник правды о доступных операциях — ACTION_REGISTRY ниже. LLM строго
ограничен этим списком при генерации ui_steps: action_name и params должны
ложиться на существующий backend action.
"""
from __future__ import annotations

import json
import re

from app.ai import dataset_card
from app.ai.llm_client import chat, is_configured
from app.state import DatasetState


# Описание каждого action для LLM: чтобы он мог писать осмысленные params.
# Любое расширение списка actions должно отражаться здесь.
ACTION_REGISTRY: list[dict] = [
    {
        "name": "drop_column",
        "what": "Soft-удаление колонок (попадают в ignore_columns, физически на диске остаются).",
        "params": {"columns": "list[str] — имена колонок"},
        "example": {"columns": ["Student_ID"]},
        "when": "id-like, constant_like, mostly_missing колонки; колонки с MI < 0.02; одна из пары с |r|>0.9.",
    },
    {
        "name": "fill_missing",
        "what": "Заполнить пропуски в выбранных колонках.",
        "params": {
            "columns": "list[str]",
            "strategy": "median | mean | mode | zero | unknown | value",
            "value": "(опц.) если strategy='value' — конкретное значение",
        },
        "example": {"columns": ["Pre_Semester_GPA"], "strategy": "median"},
        "when": "missing_pct > 0; median/mean для числовых, mode/unknown для категориальных.",
    },
    {
        "name": "remove_duplicates",
        "what": "Удалить дубликаты строк (kNN-near или exact по подмножеству колонок).",
        "params": {
            "mode": "knn (default) | exact",
            "epsilon": "(knn) float, default 0.001",
            "columns": "(exact) list[str] — какие колонки сравнивать",
        },
        "example": {"mode": "exact", "columns": ["A", "B", "C"]},
        "when": "exact_count > 0; для exact — обычно без ID-колонок.",
    },
    {
        "name": "drop_outliers",
        "what": "Удалить строки с IQR-выбросами в выбранных числовых колонках.",
        "params": {
            "columns": "list[str] | 'all'",
            "k": "float, по умолчанию 1.5 (Tukey)",
        },
        "example": {"columns": "all", "k": 1.5},
        "when": "когда выбросы заметно искажают метрики качества или распределение.",
    },
    {
        "name": "filter_quality",
        "what": "Удалить строки с quality_score ниже порога.",
        "params": {"threshold": "float, например 0.3"},
        "example": {"threshold": 0.3},
        "when": "когда mean_quality низкий, либо есть длинный хвост по below_05.",
    },
    {
        "name": "balance_classes",
        "what": "Сбалансировать классы (undersample / oversample).",
        "params": {"strategy": "undersample | oversample (зависит от реализации)"},
        "example": {"strategy": "undersample"},
        "when": "IR > 3 или max deficit_per_class > 0.3.",
    },
    {
        "name": "apply_encoding",
        "what": "Применить encoding к категориальной колонке (label / ohe / target / embedding).",
        "params": {"column": "str", "method": "label | ohe | target | embedding"},
        "example": {"column": "Major_Category", "method": "ohe"},
        "when": "перед обучением модели; выбор метода зависит от кардинальности.",
    },
    {
        "name": "fix_label",
        "what": "Исправить подозрительную разметку (требует теневой модели).",
        "params": {"strategy": "auto"},
        "example": {"strategy": "auto"},
        "when": "только когда B.shadow есть и есть подозрительные строки с P_err высокого.",
    },
]


SYSTEM_PROMPT = """Ты — ассистент по подготовке ML-датасетов. На вход — JSON
с актуальными метриками датасета и список доступных операций.

Сгенерируй пошаговую дорожную карту улучшения готовности. Ответ — СТРОГО
один JSON-объект без markdown-обёртки и без пояснений.

Действия делятся на два блока:

1. ui_steps — то, что можно сделать одним кликом через существующие UI-кнопки.
   Каждый шаг должен лечь на один из ACTION_REGISTRY: action_name + params
   ровно по схеме. Это ПРИОРИТЕТНЫЙ блок: предлагай через UI всё, что можно.

2. manual_steps — то, что нельзя сделать готовой кнопкой:
   - feature engineering через pandas-агента (с примером кода),
   - бизнес-решения (доразметить, добавить колонку извне),
   - сложные трансформации, требующие контекста.

Правила:
  - Не выдумывай факты. Опирайся ИСКЛЮЧИТЕЛЬНО на числа из контекста.
  - Если колонки в контексте нет — не предлагай action по ней.
  - Сортируй шаги по убыванию ожидаемого эффекта на балл готовности.
  - Не больше 5 шагов в каждом блоке.
  - title — короткое (3-7 слов) русское описание.
  - rationale — почему этот шаг нужен, с конкретными числами из метрик.
  - expected_gain — короткая оценка эффекта (например, "+2-3 балла", "уберёт 89% дубликатов").

Формат ответа (СТРОГО):
{
  "summary": "1-2 предложения о главных приоритетах",
  "ui_steps": [
    {
      "action_name": "drop_column",
      "params": {"columns": ["Student_ID"]},
      "title": "Убрать ID-колонку",
      "rationale": "Student_ID помечен как id-like (unique=N, missing=0), для модели бесполезен.",
      "expected_gain": "+1-2 балла"
    }
  ],
  "manual_steps": [
    {
      "title": "Через агента: добавить interaction-фичу",
      "code_hint": "df_out = df.assign(combined = df.X * df.Y)",
      "rationale": "MI у X и Y по отдельности слабый; их произведение может дать сигнал.",
      "expected_gain": "+3-5 баллов"
    }
  ]
}"""


def _parse_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Снять возможную ```json ... ``` обёртку.
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    # Первый сбалансированный {…} в строке.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"LLM вернул не JSON: {text[:300]!r}")


def _validate_ui_steps(steps: list) -> list:
    """Отбрасываем ui_steps, которые ссылаются на несуществующий action_name."""
    valid_names = {a["name"] for a in ACTION_REGISTRY}
    cleaned: list[dict] = []
    for s in steps or []:
        if not isinstance(s, dict):
            continue
        name = s.get("action_name")
        if name not in valid_names:
            continue
        cleaned.append({
            "action_name": name,
            "params": s.get("params") or {},
            "title": str(s.get("title") or name),
            "rationale": str(s.get("rationale") or ""),
            "expected_gain": str(s.get("expected_gain") or ""),
        })
    return cleaned


def _validate_manual_steps(steps: list) -> list:
    cleaned: list[dict] = []
    for s in steps or []:
        if not isinstance(s, dict):
            continue
        title = s.get("title")
        if not title:
            continue
        cleaned.append({
            "title": str(title),
            "code_hint": str(s.get("code_hint") or ""),
            "rationale": str(s.get("rationale") or ""),
            "expected_gain": str(s.get("expected_gain") or ""),
        })
    return cleaned


def generate(state: DatasetState) -> dict:
    if not is_configured():
        return {
            "status": "llm_not_configured",
            "summary": "LLM не сконфигурирован (нет OPENAI_API_KEY).",
            "ui_steps": [],
            "manual_steps": [],
        }

    ctx = dataset_card.build_context(state)
    registry_block = json.dumps(ACTION_REGISTRY, ensure_ascii=False, indent=2)

    user_msg = (
        "Доступные UI-actions (используй ТОЛЬКО эти имена и схему params в ui_steps):\n"
        f"```json\n{registry_block}\n```\n\n"
        "Контекст датасета:\n"
        f"```json\n{json.dumps(ctx, ensure_ascii=False)}\n```\n\n"
        "Сгенерируй дорожную карту."
    )

    result = chat(system=SYSTEM_PROMPT, user=user_msg, max_tokens=2500, temperature=0.3)
    if result.status != "ok":
        return {
            "status": result.status,
            "summary": f"LLM ответил с ошибкой: {result.error or result.status}",
            "ui_steps": [],
            "manual_steps": [],
            "model": result.model,
        }

    try:
        payload = _parse_json(result.text)
    except ValueError as e:
        return {
            "status": "parse_error",
            "summary": "LLM вернул неразборчивый ответ.",
            "error": str(e),
            "raw": result.text[:500],
            "ui_steps": [],
            "manual_steps": [],
            "model": result.model,
        }

    return {
        "status": "ok",
        "summary": str(payload.get("summary") or ""),
        "ui_steps": _validate_ui_steps(payload.get("ui_steps") or []),
        "manual_steps": _validate_manual_steps(payload.get("manual_steps") or []),
        "model": result.model,
    }
