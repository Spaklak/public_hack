"""End-to-end test for actions + AI Dataset Card.

Run directly:
    .venv/bin/python backend/tests/test_actions_ai.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.actions import ACTIONS
from app.ai import dataset_card, llm_client
from app.api._common import ensure_state
from app.config import STORAGE_DIR
from app.core.detect import detect_mode_and_label
from app.core.io_utils import save_parquet
from app.services.diff import diff_metrics
from app.services.pipeline import run_full
from app.state import STORE, DatasetState


CSV_PATH = Path(__file__).resolve().parents[2] / "ai_student_impact_dataset (1).csv"


def _bootstrap_state() -> DatasetState:
    df = pd.read_csv(CSV_PATH).iloc[:5000].copy()
    detection = detect_mode_and_label(df)
    assert detection["mode"] == "B"
    parquet_path = str(STORAGE_DIR / "smoke_actions.parquet")
    save_parquet(df, parquet_path)
    vid = "smoke_v1"
    state = DatasetState(
        version_id=vid,
        df=df,
        parquet_path=parquet_path,
        file_meta={"name": CSV_PATH.name, "size_bytes": CSV_PATH.stat().st_size},
        detected_mode=detection["mode"],
        label_column=detection["label"],
        ignore_columns=["Student_ID"],
        task_type="classification",
    )
    STORE[vid] = state
    run_full(state, sample_for_neighbors=2000)
    return state


def _run_action(state: DatasetState, name: str, params: dict) -> DatasetState:
    fn = ACTIONS[name]
    before = dict(state.metrics)
    result = fn(state, params)
    new_state = result.new_state
    run_full(new_state, sample_for_neighbors=2000)
    diff = diff_metrics(before, new_state.metrics)
    print(f"[{name}] new_vid={new_state.version_id[:8]} parent={new_state.parent_version_id[:8]} "
          f"rows={len(new_state.df)} cols={len(new_state.df.columns)} diff_keys={list(diff.keys())}")
    # core invariants
    assert new_state.version_id != state.version_id
    assert new_state.parent_version_id == state.version_id
    assert new_state.action_name == name
    assert new_state.action_log and new_state.action_log[-1]["action_name"] == name
    assert new_state.metrics
    assert diff  # at least n_rows/n_cols should be present
    return new_state


def test_drop_column(parent: DatasetState) -> DatasetState:
    # drop a low-MI numeric column
    return _run_action(parent, "drop_column", {"columns": ["Pre_Semester_GPA"]})


def test_fill_missing(parent: DatasetState) -> DatasetState | None:
    # find a column with NaNs
    df = parent.df
    candidates = [c for c in df.columns if df[c].isna().any() and c != parent.label_column]
    if not candidates:
        print("[fill_missing] no missing values in the slice — skipping")
        return None
    col = candidates[0]
    series = df[col]
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        strategy = "median"
    else:
        strategy = "mode"
    return _run_action(parent, "fill_missing", {"column": col, "strategy": strategy})


def test_remove_duplicates(parent: DatasetState) -> DatasetState | None:
    # inject 3 exact duplicates
    df = parent.df.copy()
    df.loc[len(df)] = df.iloc[0]
    df.loc[len(df)] = df.iloc[0]
    df.loc[len(df)] = df.iloc[1]
    new_vid = "smoke_dup_seed"
    parquet_path = str(STORAGE_DIR / "smoke_dup_seed.parquet")
    save_parquet(df, parquet_path)
    state = DatasetState(
        version_id=new_vid,
        df=df,
        parquet_path=parquet_path,
        file_meta=dict(parent.file_meta),
        detected_mode=parent.detected_mode,
        label_column=parent.label_column,
        ignore_columns=list(parent.ignore_columns),
        task_type=parent.task_type,
    )
    STORE[new_vid] = state
    run_full(state, sample_for_neighbors=2000)
    return _run_action(state, "remove_duplicates", {"keep": "first"})


def test_filter_quality(parent: DatasetState) -> DatasetState | None:
    # use a high threshold so something gets removed
    u5 = parent.metrics.get("U5") or {}
    threshold = max(0.5, float(u5.get("p10", 0.3)) + 1e-3)
    threshold = min(threshold, 0.95)
    # ensure threshold removes >=1 row
    quality = parent.extras.get("quality_score")
    if quality is None or not (quality < threshold).any():
        print(f"[filter_quality] no rows below {threshold} — skipping")
        return None
    return _run_action(parent, "filter_quality", {"threshold": threshold})


def test_fix_label(parent: DatasetState) -> DatasetState:
    return _run_action(parent, "fix_label", {"changes": [{"row_idx": 0, "new_label": "High"}]})


def test_ai_card_fallback(state: DatasetState) -> None:
    # disable LLM
    import app.ai.llm_client as lc
    saved = lc.OPENAI_API_KEY
    lc.OPENAI_API_KEY = None
    try:
        result = dataset_card.generate(state)
        assert result["status"] == "llm_not_configured"
        assert "##" in result["markdown"]
        print(f"[ai_card][fallback] md_len={len(result['markdown'])} status={result['status']}")
    finally:
        lc.OPENAI_API_KEY = saved


def test_ai_card_with_mock(state: DatasetState) -> None:
    from app.ai.llm_client import ChatResult
    saved_chat = dataset_card.chat
    def fake_chat(system, user, **kw):  # noqa: ARG001
        return ChatResult(status="ok", text="## fake card\n\n**hello**\n\n- one\n- two\n", model="mock-model")
    dataset_card.chat = fake_chat
    try:
        result = dataset_card.generate(state)
        assert result["status"] == "ok"
        assert "fake card" in result["markdown"]
        print(f"[ai_card][mock] md_len={len(result['markdown'])} status={result['status']}")
    finally:
        dataset_card.chat = saved_chat


def main() -> int:
    print("Bootstrapping v1…")
    v1 = _bootstrap_state()
    print(f"v1 ready: rows={len(v1.df)} mode={v1.detected_mode} label={v1.label_column}")

    v2 = test_drop_column(v1)
    test_fix_label(v2)
    test_remove_duplicates(v1)
    test_fill_missing(v1)
    test_filter_quality(v1)

    # lineage check
    from app.state import STORE as _STORE
    print(f"\nlineage(v2): {len(v2.action_log)} entries")
    assert ensure_state(v2.version_id) is v2

    test_ai_card_fallback(v1)
    test_ai_card_with_mock(v1)

    print("\nACTIONS + AI CARD OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
