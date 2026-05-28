from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# allow running with: .venv/bin/python backend/tests/test_smoke.py
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import STORAGE_DIR
from app.core.detect import detect_mode_and_label
from app.core.io_utils import save_parquet
from app.services.pipeline import run_full
from app.state import DatasetState


CSV_PATH = Path(__file__).resolve().parents[2] / "ai_student_impact_dataset (1).csv"


def main() -> int:
    print(f"Loading: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows, {df.shape[1]} columns")

    detection = detect_mode_and_label(df)
    print("detection:", {k: v for k, v in detection.items() if k != "candidates"})
    print("top candidates:")
    for c in detection["candidates"][:5]:
        print(f"  - {c.column}: score={c.score} ({c.reason})")

    assert detection["mode"] == "B", f"Expected B, got {detection['mode']}"
    assert detection["label"] == "Burnout_Risk_Level", f"Got {detection['label']}"

    parquet_path = str(STORAGE_DIR / "smoke.parquet")
    save_parquet(df, parquet_path)

    state = DatasetState(
        version_id="smoke",
        df=df,
        parquet_path=parquet_path,
        file_meta={"name": CSV_PATH.name, "size_bytes": CSV_PATH.stat().st_size},
        detected_mode=detection["mode"],
        label_column=detection["label"],
        ignore_columns=["Student_ID"],
        task_type="classification",
    )

    result = run_full(state, sample_for_neighbors=5000)
    print(f"pipeline elapsed: {result['elapsed_ms']} ms")
    print(f"metric keys: {result['metric_keys']}")
    if result["warnings"]:
        print(f"WARNINGS: {result['warnings']}")

    expected = {"U1", "U2", "U3", "U4", "U5", "U6", "B.balance", "B.mutual_info", "B.anomaly"}
    missing = expected - set(state.metrics.keys())
    assert not missing, f"Missing metric keys: {missing}"

    u1 = state.metrics["U1"]
    print(f"\nU1: n_rows={u1['n_rows']}, classes={u1['classes']}, mode={u1['detected_mode']}")

    b = state.metrics["B.balance"]
    print(f"B.balance: IR={b['IR']}, deficit={b['deficit_per_class']}")

    mi = state.metrics["B.mutual_info"]
    if "scores_normalized" in mi:
        top_mi = sorted(mi["scores_normalized"].items(), key=lambda x: -x[1])[:5]
        print("B.mutual_info top-5:", top_mi)

    u6_flags = state.metrics["U6"].get("flags", {})
    print(f"U6 multicollinear: {u6_flags.get('multicollinear_pairs')}")
    print(f"U6 weak_with_label: {u6_flags.get('weak_with_label')}")

    u4 = state.metrics["U4"]
    print(f"U4: exact={u4.get('exact_count')}, near={u4.get('near_count')}, dup_mean={u4.get('duplicate_score_mean')}")

    u5 = state.metrics["U5"]
    print(f"U5: mean_quality={u5['mean']}, below_0.5={u5['below_05']}, below_0.3={u5['below_03']}")

    anom = state.metrics["B.anomaly"]
    if "top_anomalies" in anom:
        print(f"B.anomaly top-3: {anom['top_anomalies'][:3]}")

    print("\nSMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
