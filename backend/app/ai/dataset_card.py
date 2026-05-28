from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from app.ai.llm_client import ChatResult, chat
from app.state import DatasetState


SYSTEM_PROMPT = (
    "Ты — ассистент по подготовке ML-датасетов. На вход получаешь компактный JSON "
    "с метриками датасета. Пиши ответ на русском в формате markdown. Опирайся "
    "ИСКЛЮЧИТЕЛЬНО на числа из JSON — не выдумывай факты, не делай предположений "
    "о бизнес-домене, если он не указан явно. Если данных по разделу нет — "
    "напиши \"данных нет\" и не придумывай. Будь конкретен: называй точные "
    "значения метрик и имена колонок."
)


USER_TEMPLATE = """Вот компактный отчёт о датасете в JSON. Сгенерируй короткий и полезный markdown-обзор. Структура:

## <Заголовок> (используй имя файла)

**Размер:** N строк × M колонок · режим: <detected_mode> · задача: <task_type>

### Что это за датасет
1–2 предложения о составе колонок и задаче, опираясь на список колонок и метку.

### Метка
Если есть label — назови колонку, классы и распределение из `label.distribution`.

### Сильные стороны 🟢
Чёткие плюсы: высокий mean_quality, отсутствие дубликатов, информативные фичи (топ MI), хороший баланс.

### Серьёзные сигналы 🔴
Опасности: высокий IR (>5) или max deficit_per_class (>0.4), leakage_suspects из MI (>0.95), suspicious_with_label, много id_like/constant_like/mostly_missing колонок, низкий mean_quality (<0.5), много exact_duplicates.

### Предупреждения 🟡
Менее критичные: multicollinear_pairs, weak_with_label, средний баланс, единичные near-дубликаты.

### Рекомендуемые первые шаги
3–5 пронумерованных шагов с конкретными колонками и действиями (drop, fill_missing, remove_duplicates, filter_quality, fix_label). Каждый — одна строка.

Правила:
— Все секции обязательны, но если для секции нет содержания — напиши коротко «—».
— Не добавляй секций сверх перечисленных.
— Не добавляй блок ```json``` с исходными данными.

JSON-отчёт:
```json
{ctx}
```
"""


def _top_mi(mi: dict | None, top_k: int = 10) -> list[dict]:
    if not isinstance(mi, dict):
        return []
    scores = mi.get("scores_normalized") or {}
    if not scores:
        return []
    items = sorted(scores.items(), key=lambda kv: -float(kv[1] or 0))[:top_k]
    return [{"feature": k, "mi": round(float(v or 0), 4)} for k, v in items]


def build_context(state: DatasetState) -> dict:
    m = state.metrics or {}
    u1 = m.get("U1") or {}
    u2 = m.get("U2") or {}
    u4 = m.get("U4") or {}
    u5 = m.get("U5") or {}
    u6 = m.get("U6") or {}
    u7 = m.get("U7") or {}
    mi = m.get("B.mutual_info") or {}
    balance = m.get("B.balance") or {}
    shadow = m.get("B.shadow") or {}

    file_meta = state.file_meta or {}

    # Column list — top 20 with key per-col signals.
    cols_info: list[dict] = []
    per_col_missing = (u2.get("per_column") or {}) if isinstance(u2, dict) else {}
    mi_norm = (mi.get("scores_normalized") or {}) if isinstance(mi, dict) else {}
    for col in (u1.get("columns") or [])[:60]:
        name = col.get("name")
        info = {
            "name": name,
            "dtype": col.get("dtype"),
            "role": col.get("role"),
        }
        pc = per_col_missing.get(name) if isinstance(per_col_missing, dict) else None
        if isinstance(pc, dict):
            if "missing_pct" in pc:
                info["missing_pct"] = pc.get("missing_pct")
            if "unique_pct" in pc:
                info["unique_pct"] = pc.get("unique_pct")
            flags = [k for k in ("id_like", "constant_like", "mostly_missing") if pc.get(k)]
            if flags:
                info["flags"] = flags
        if name in mi_norm:
            info["mi"] = round(float(mi_norm[name] or 0), 4)
        cols_info.append(info)

    label_info: dict | None = None
    if state.label_column:
        label_info = {
            "column": state.label_column,
            "classes": u1.get("classes"),
            "distribution": balance.get("p_emp"),
            "counts": balance.get("counts"),
        }

    key_metrics = {
        "ir": balance.get("IR"),
        "deficit_per_class": balance.get("deficit_per_class"),
        "mean_quality": u5.get("mean"),
        "quality_below_03": u5.get("below_03"),
        "quality_below_05": u5.get("below_05"),
        "exact_duplicates": u4.get("exact_count"),
        "near_duplicates": u4.get("near_count"),
        "rows_with_any_missing": u2.get("rows_with_any_missing"),
        "mean_missing_per_row": u2.get("mean_missing_per_row"),
        "mi_max": (mi.get("max_value") if isinstance(mi, dict) else None),
        "shadow_mean_p_err": (
            shadow.get("p_err", {}).get("mean") if isinstance(shadow, dict) else None
        ),
        "shadow_cv_accuracy": (
            shadow.get("cv", {}).get("accuracy") if isinstance(shadow, dict) else None
        ),
    }

    flags = {
        "id_like": [c for c, info in (per_col_missing or {}).items() if isinstance(info, dict) and info.get("id_like")],
        "constant_like": [c for c, info in (per_col_missing or {}).items() if isinstance(info, dict) and info.get("constant_like")],
        "mostly_missing": [c for c, info in (per_col_missing or {}).items() if isinstance(info, dict) and info.get("mostly_missing")],
    }

    if isinstance(u6, dict):
        u6_flags = u6.get("flags") or {}
        flags["multicollinear_pairs"] = u6_flags.get("multicollinear_pairs", [])[:10] if isinstance(u6_flags.get("multicollinear_pairs"), list) else []
        flags["weak_with_label"] = u6_flags.get("weak_with_label", [])[:10] if isinstance(u6_flags.get("weak_with_label"), list) else []
        flags["suspicious_with_label"] = u6_flags.get("suspicious_with_label", [])[:10] if isinstance(u6_flags.get("suspicious_with_label"), list) else []
    if isinstance(mi, dict):
        mi_flags = mi.get("flags") or {}
        flags["leakage_suspects"] = mi_flags.get("leakage_suspects", [])
        flags["uninformative"] = mi_flags.get("uninformative", [])

    encoding_recs: list[dict] = []
    if isinstance(u7, dict):
        recs = u7.get("recommendations") or u7.get("per_column") or []
        if isinstance(recs, list):
            encoding_recs = recs[:15]

    return {
        "meta": {
            "filename": file_meta.get("name"),
            "n_rows": u1.get("n_rows"),
            "n_cols": u1.get("n_columns_total"),
            "n_features": u1.get("n_features"),
            "detected_mode": state.detected_mode,
            "task_type": u1.get("task_type"),
        },
        "label": label_info,
        "columns": cols_info,
        "top_mi": _top_mi(mi, 10),
        "key_metrics": {k: v for k, v in key_metrics.items() if v is not None},
        "flags": flags,
        "encoding_recommendations": encoding_recs,
    }


def render_prompt(ctx: dict) -> tuple[str, str]:
    user = USER_TEMPLATE.replace(
        "{ctx}",
        json.dumps(ctx, ensure_ascii=False, default=str, indent=2),
    )
    return SYSTEM_PROMPT, user


def fallback_markdown(state: DatasetState, ctx: dict | None = None) -> str:
    ctx = ctx or build_context(state)
    meta = ctx.get("meta") or {}
    label = ctx.get("label") or {}
    km = ctx.get("key_metrics") or {}
    flags = ctx.get("flags") or {}
    top_mi = ctx.get("top_mi") or []

    filename = meta.get("filename") or "dataset"
    n_rows = meta.get("n_rows")
    n_cols = meta.get("n_cols")
    detected_mode = meta.get("detected_mode") or "—"
    task = meta.get("task_type") or "—"

    lines: list[str] = [
        f"## {filename}",
        "",
        f"**Размер:** {n_rows} строк × {n_cols} колонок · режим: `{detected_mode}` · задача: `{task}`",
        "",
        "### Что это за датасет",
        "Автогенерация выполнена без LLM (ключ `OPENAI_API_KEY` не задан). Это детерминированная сводка из посчитанных метрик.",
        "",
        "### Метка",
    ]

    if label and label.get("column"):
        classes = label.get("classes") or []
        dist = label.get("distribution") or {}
        lines.append(
            f"Колонка `{label['column']}`, классов: {len(classes)}."
        )
        if dist:
            parts = [f"`{c}`: {round(float(v) * 100, 1)}%" for c, v in dist.items()]
            lines.append("Распределение — " + ", ".join(parts) + ".")
    else:
        lines.append("Метка не определена.")

    lines += ["", "### Сильные стороны 🟢"]
    strengths = []
    if isinstance(km.get("mean_quality"), (int, float)) and km["mean_quality"] >= 0.7:
        strengths.append(f"Высокий средний Quality: **{km['mean_quality']:.2f}**.")
    if km.get("exact_duplicates") == 0:
        strengths.append("Точных дубликатов нет.")
    if top_mi and any(item.get("mi", 0) >= 0.5 for item in top_mi):
        good = [f"`{i['feature']}`" for i in top_mi[:3] if i.get("mi", 0) >= 0.3]
        if good:
            strengths.append("Информативные фичи: " + ", ".join(good) + ".")
    def _max_deficit(d: Any) -> float | None:
        if not isinstance(d, dict) or not d:
            return None
        try:
            return max(float(v) for v in d.values())
        except (TypeError, ValueError):
            return None

    max_def = _max_deficit(km.get("deficit_per_class"))
    if max_def is not None and max_def < 0.1 and isinstance(km.get("ir"), (int, float)) and km["ir"] < 1.5:
        strengths.append(f"Баланс классов хороший (IR = {km['ir']:.2f}, макс. дефицит {max_def*100:.0f}%).")
    lines.append("\n".join(f"- {s}" for s in strengths) if strengths else "—")

    lines += ["", "### Серьёзные сигналы 🔴"]
    serious = []
    if (isinstance(km.get("ir"), (int, float)) and km["ir"] > 5) or (max_def is not None and max_def > 0.4):
        serious.append(f"Сильный дисбаланс классов: IR = **{km.get('ir')}**, макс. дефицит = **{max_def*100:.0f}%**." if max_def is not None else f"Сильный дисбаланс классов: IR = **{km.get('ir')}**.")
    if flags.get("leakage_suspects"):
        serious.append(f"Подозрение на утечку через MI: {', '.join('`'+c+'`' for c in flags['leakage_suspects'][:5])}.")
    if flags.get("suspicious_with_label"):
        serious.append(f"Слишком сильная корреляция с меткой: {', '.join('`'+c+'`' for c in flags['suspicious_with_label'][:5])}.")
    if km.get("exact_duplicates") and km["exact_duplicates"] > 0:
        serious.append(f"Точных дубликатов: **{km['exact_duplicates']}**.")
    if flags.get("id_like"):
        serious.append(f"ID-подобные колонки: {', '.join('`'+c+'`' for c in flags['id_like'][:5])}.")
    if isinstance(km.get("mean_quality"), (int, float)) and km["mean_quality"] < 0.5:
        serious.append(f"Низкий средний Quality: **{km['mean_quality']:.2f}**.")
    lines.append("\n".join(f"- {s}" for s in serious) if serious else "—")

    lines += ["", "### Предупреждения 🟡"]
    warn = []
    if flags.get("multicollinear_pairs"):
        pairs = flags["multicollinear_pairs"][:3]
        warn.append(f"Мультиколлинеарность: {len(flags['multicollinear_pairs'])} пар, например {pairs}.")
    if flags.get("weak_with_label"):
        warn.append(f"Слабая связь с меткой: {', '.join('`'+c+'`' for c in flags['weak_with_label'][:5])}.")
    if flags.get("mostly_missing"):
        warn.append(f"В основном пустые колонки: {', '.join('`'+c+'`' for c in flags['mostly_missing'][:5])}.")
    if km.get("near_duplicates") and km["near_duplicates"] > 0:
        warn.append(f"Околодубликатов: {km['near_duplicates']}.")
    lines.append("\n".join(f"- {s}" for s in warn) if warn else "—")

    lines += ["", "### Рекомендуемые первые шаги"]
    steps: list[str] = []
    if flags.get("id_like"):
        steps.append(f"`drop_column` для {', '.join('`'+c+'`' for c in flags['id_like'][:3])} (ID-подобные).")
    if flags.get("constant_like"):
        steps.append(f"`drop_column` для {', '.join('`'+c+'`' for c in flags['constant_like'][:3])} (константные).")
    if km.get("exact_duplicates") and km["exact_duplicates"] > 0:
        steps.append(f"`remove_duplicates` — устранить {km['exact_duplicates']} дубликатов.")
    if isinstance(km.get("mean_quality"), (int, float)) and km["mean_quality"] < 0.6:
        steps.append("`filter_quality` с threshold = 0.3 чтобы отсечь самые мусорные строки.")
    if (isinstance(km.get("ir"), (int, float)) and km["ir"] > 5) or (max_def is not None and max_def > 0.4):
        steps.append("`balance_classes` (oversample / SMOTE) или `class_weight='balanced'` у модели.")
    if flags.get("mostly_missing"):
        steps.append(f"`fill_missing` для {', '.join('`'+c+'`' for c in flags['mostly_missing'][:3])} либо `drop_column`.")
    if not steps:
        steps.append("Действий критической важности не выявлено — можно переходить к обучению модели.")
    for i, s in enumerate(steps, 1):
        lines.append(f"{i}. {s}")

    return "\n".join(lines)


def generate(state: DatasetState) -> dict:
    """Returns dict with keys: status, markdown, model, error."""
    ctx = build_context(state)
    system, user = render_prompt(ctx)
    result: ChatResult = chat(system, user)

    if result.status == "ok":
        return {
            "status": "ok",
            "markdown": result.text,
            "model": result.model,
            "error": None,
        }

    return {
        "status": result.status,
        "markdown": fallback_markdown(state, ctx),
        "model": result.model,
        "error": result.error,
    }


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
