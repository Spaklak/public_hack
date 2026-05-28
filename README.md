# DataForge AI

> Не платформа для EDA — агент, который делает EDA за вас.

AI-агент для аудита и подготовки табличных CSV-датасетов под задачи ML-классификации.
Загрузите CSV — агент сам решает, какие из 14 EDA-метрик имеют смысл, прогоняет их,
оценивает «готовность» датасета по шкале 0–100 и предлагает приоритизированную дорожную
карту действий с прогнозом эффекта.

**Хакатон-проект** для трека «Классика» хакатона «Весенний код» (РТУ МИРЭА, 2026).

---

## Содержание

- [Что внутри](#что-внутри)
- [Стек](#стек)
- [Быстрый старт](#быстрый-старт)
- [Переменные окружения](#переменные-окружения)
- [API](#api)
- [Структура репозитория](#структура-репозитория)
- [Бенчмарк LLM](#бенчмарк-llm)
- [Тесты](#тесты)
- [Презентация](#презентация)

---

## Что внутри

- **Авто-детект режима** (A1 / A2 / B / C) — есть метки или нет, есть ли предсказания.
- **14 EDA-метрик:** U1 структура, U2 пропуски, U3 профили, U4 дубликаты, U5 quality,
  U6 корреляции (Pearson/Spearman/η²/Cramér's V), U7 категориальные, U8 IQR-выбросы,
  B-balance, B-mutual_info, B-anomaly, A1.5 дисбаланс, A1.7 аномалии, A1.9 Readiness 0–100.
- **Теневая модель** (LogReg + 5-fold CV + SHAP) — оценка `P_err` для каждого объекта.
- **LangGraph-агент** Plan → Execute → Verify с conditional routing.
  Схема — [presentation/charts/05_agent_langgraph.png](presentation/charts/05_agent_langgraph.png).
- **Дорожная карта** — приоритизированный список действий с прогнозом изменения Readiness.
- **Copy-on-write версионирование** датасета через parquet-снимки.
- **AI Dataset Card** — авто-резюме структуры, классов, проблем и рекомендаций (через LLM).

---

## Стек

| Слой | Технологии |
|---|---|
| Backend | FastAPI 0.110+, Pydantic 2, uvicorn |
| Agent | LangGraph 0.2 (Plan → Execute → Verify) |
| Data | pandas 2.2, numpy, scikit-learn 1.4, scipy, imbalanced-learn |
| ML | SHAP, CatBoost, LogReg shadow-model |
| LLM | OpenAI-compatible SDK (любой совместимый endpoint) |
| Storage | parquet-снимки на локальной FS (volume в Docker) |
| Frontend | Static SPA (vanilla JS, Inter + JetBrains Mono) |
| Tests | pytest |

Никаких Postgres / Redis / Celery — намеренно минимальный стек, всё работает в одном процессе.

---

## Быстрый старт

### Через Docker (рекомендуется)

```bash
git clone <repo-url> dataforge && cd dataforge
cp .env.example .env          # заполните OPENAI_API_KEY
docker compose up -d --build
```

Откройте http://localhost:8000/.

**Стоп:** `docker compose down`
**Очистить storage:** `docker compose down -v`

### Локально (без Docker)

Требуется Python 3.11+.

```bash
git clone <repo-url> dataforge && cd dataforge
cp .env.example .env          # заполните OPENAI_API_KEY

python3.11 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt

.venv/bin/uvicorn app.main:app --reload --port 8000 --app-dir backend
```

**Storage** при локальном запуске — `/tmp/dataforge` (переопределяется через
`DATAFORGE_STORAGE_DIR`).

**Swagger UI:** http://localhost:8000/docs

---

## Переменные окружения

Все переменные читаются из корневого `.env` (см. [.env.example](.env.example)).

### LLM (для AI Dataset Card и агента)

| Переменная | По умолчанию | Описание |
|---|---|---|
| `OPENAI_API_KEY` | _не задан_ | Без него endpoint вернёт детерминированный fallback. |
| `OPENAI_BASE_URL` | _не задан_ | Кастомный endpoint (OpenRouter, RouterAI, локальный llama.cpp). |
| `OPENAI_MODEL` | `gpt-4o-mini` | Имя модели на выбранном endpoint'е. |
| `OPENAI_TIMEOUT_S` | `30` | Таймаут запроса в секундах. |

Совместимо с любым OpenAI-style API: OpenAI, Azure OpenAI, OpenRouter, RouterAI (РФ-прокси
с Gemini/Claude), локальный llama.cpp / ollama, vLLM.

### GigaChat (только для бенчмарка)

| Переменная | Описание |
|---|---|
| `GIGACHAT_SCOPE` | `GIGACHAT_API_CORP` или `GIGACHAT_API_PERS` |
| `GIGA_CHAT_API_KEY` | Authorization-токен (base64) |

Используется только в [notebooks/benchmark_test.ipynb](notebooks/benchmark_test.ipynb).

### Хранилище

| Переменная | По умолчанию | Описание |
|---|---|---|
| `DATAFORGE_STORAGE_DIR` | `/tmp/dataforge` (local) / `/var/lib/dataforge` (docker) | Каталог под parquet-снимки и метаданные. |

---

## API

Префикс — `/api/v1`. Подробный список с параметрами действий и AI Card —
в [backend/README.md](backend/README.md).

| Метод | Path | Назначение |
|---|---|---|
| `GET` | `/health` | Проверка живости. |
| `POST` | `/upload` | Загрузить CSV. Возвращает `version_id`, U1, авто-детект режима/label. |
| `POST` | `/datasets/{vid}/configure` | Переопределить label, ignore_columns, task_type. |
| `POST` | `/datasets/{vid}/analyze` | Прогон U2–U6 + B-метрик. |
| `GET` | `/datasets/{vid}/eda` | Все накопленные метрики. |
| `POST` | `/datasets/{vid}/shadow` | Обучить теневую модель (LogReg + CV + SHAP). |
| `GET` | `/datasets/{vid}/actions` | Доступные действия. |
| `POST` | `/datasets/{vid}/actions/{name}` | Применить действие — создаёт новую версию. |
| `GET` | `/datasets/{vid}/lineage` | Цепочка версий от корня. |
| `POST` | `/datasets/{vid}/ai/card` | Сгенерировать AI Dataset Card. |
| `POST` | `/agent/chat` | Чат-эндпоинт LangGraph-агента. |

### Доступные действия

| Действие | Параметры |
|---|---|
| `drop_column` | `{"columns": ["A", "B"]}` — soft-delete через `ignore_columns` |
| `fill_missing` | `{"column": "X", "strategy": "median\|mean\|zero\|mode\|unknown\|value", "value": <any>}` |
| `remove_duplicates` | `{"epsilon": 0.001, "keep": "first"}` |
| `filter_quality` | `{"threshold": 0.3}` |
| `fix_label` | `{"changes": [{"row_idx": 1234, "new_label": "High"}]}` |

### Быстрый сценарий через curl

```bash
# 1. Загрузка
curl -F "file=@./data/example.csv" http://localhost:8000/api/v1/upload | jq .
VID=<скопировать version_id>

# 2. Анализ
curl -X POST http://localhost:8000/api/v1/datasets/$VID/analyze \
  -H 'content-type: application/json' -d '{}' | jq '.metrics | keys'

# 3. AI Dataset Card
curl -X POST http://localhost:8000/api/v1/datasets/$VID/ai/card | jq .markdown
```

---

## Структура репозитория

```
.
├── backend/
│   ├── app/
│   │   ├── agent/          # LangGraph-агент: graph, nodes, routing, prompts
│   │   ├── api/            # FastAPI routers
│   │   ├── actions/        # Действия над датасетом (создают новую версию)
│   │   ├── metrics/        # U1–U8, B-метрики
│   │   ├── ai/             # AI Dataset Card
│   │   ├── services/       # CSV, storage, snapshots
│   │   ├── core/           # detection, label/mode auto-detect
│   │   ├── config.py
│   │   └── main.py         # FastAPI entrypoint
│   ├── static/             # Frontend SPA (index.html + css + js)
│   ├── tests/
│   └── requirements.txt
│
├── data/
│   ├── pandas_benchmark.csv         # 100 задач для бенчмарка LLM
│   └── benchmark_results/           # Результаты прогонов моделей
│
├── notebooks/
│   ├── benchmark_test.ipynb         # Прогон моделей через бенчмарк
│   └── benchmark_results_preview.ipynb  # LLM-as-Judge + графики
│
├── presentation/
│   ├── generate_charts.py           # Графики бенчмарка (PNG)
│   ├── generate_agent_graph.py      # Схема LangGraph-агента (PNG)
│   ├── charts/                      # Готовые PNG для презентации
│   └── fonts/                       # Inter + JetBrains Mono (опц.)
│
├── docker-compose.yml
├── Dockerfile
├── .env.example
└── README.md
```

---

## Бенчмарк LLM

Собственный pandas-бенчмарк для выбора LLM под задачи EDA-агента.

- **100 задач**, **58 типов** (aggregation, groupby, merge_asof, RFM, funnel, forecast, time+anomaly и т.д.)
- **3 уровня сложности:** easy / medium / hard
- **LLM-as-Judge** (gemini-3.1-flash-lite, temperature=0) с письменным обоснованием
- **Score** ∈ {0, 0.5, 1.0}

### Результаты

| Модель | Сумма / 100 | EASY | MEDIUM | HARD |
|---|---|---|---|---|
| **gemini-flash-lite** | **92.5** | 97.1% | 93.6% | **84.6%** |
| deepseek-v4-pro | 88.5 | 97.1% | 92.3% | 71.2% |
| gigachat-2-max | 86.5 | 95.7% | 91.0% | 67.3% |

На простых задачах все модели работают одинаково. На сложных EDA-сценариях
(forecast, RFM, funnel, time+anomaly) Gemini Flash Lite **уходит вперёд на 13–17 п.п.**

### Воспроизвести

```bash
# 1. Заполнить .env (нужны OPENAI_API_KEY и/или GIGA_CHAT_API_KEY)
# 2. Открыть jupyter и прогнать бенчмарк
.venv/bin/jupyter notebook notebooks/benchmark_test.ipynb

# Результаты появятся в data/benchmark_results/results_<model>.csv
# Анализ + графики:
.venv/bin/jupyter notebook notebooks/benchmark_results_preview.ipynb
```

### Графики для презентации

```bash
.venv/bin/python presentation/generate_charts.py        # 4 PNG бенчмарка
.venv/bin/python presentation/generate_agent_graph.py   # схема LangGraph
```

---

## Тесты

```bash
.venv/bin/pip install pytest
.venv/bin/pytest backend/tests/ -v
```

---

## Презентация

ТЗ для дизайнера и готовые PNG-графики:

- [presentation/charts/](presentation/charts/) — PNG в стиле проекта
- Схема агента — [05_agent_langgraph.png](presentation/charts/05_agent_langgraph.png)
- Бенчмарк — [01_benchmark_main.png](presentation/charts/01_benchmark_main.png),
  [02_benchmark_by_difficulty.png](presentation/charts/02_benchmark_by_difficulty.png),
  [03_benchmark_score_distribution.png](presentation/charts/03_benchmark_score_distribution.png),
  [04_benchmark_heatmap_hard.png](presentation/charts/04_benchmark_heatmap_hard.png)
