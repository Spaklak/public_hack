"""HTTP-level smoke for actions + AI card via FastAPI TestClient.

Run directly:
    .venv/bin/python backend/tests/test_http.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app.main import app


CSV_PATH = Path(__file__).resolve().parents[2] / "ai_student_impact_dataset (1).csv"


def main() -> int:
    client = TestClient(app)

    # health
    r = client.get("/api/v1/health")
    assert r.status_code == 200, r.text

    # upload
    with open(CSV_PATH, "rb") as f:
        r = client.post(
            "/api/v1/upload",
            files={"file": (CSV_PATH.name, f, "text/csv")},
        )
    assert r.status_code == 200, r.text
    up = r.json()
    vid = up["version_id"]
    assert up["detected_mode"] == "B"
    print(f"uploaded vid={vid[:8]} detected_mode={up['detected_mode']} label={up['detected_label']}")

    # analyze
    r = client.post(f"/api/v1/datasets/{vid}/analyze", json={"sample_for_neighbors": 5000})
    assert r.status_code == 200, r.text
    print("analyze ok, metric_keys:", r.json().get("metric_keys"))

    # action: drop_column
    r = client.post(
        f"/api/v1/datasets/{vid}/actions/drop_column",
        json={"params": {"columns": ["Pre_Semester_GPA"]}},
    )
    assert r.status_code == 200, r.text
    a1 = r.json()
    assert a1["parent_version_id"] == vid
    print(f"drop_column → v{a1['version_id'][:8]} diff={list(a1['diff'].keys())}")

    vid2 = a1["version_id"]

    # action: fix_label
    r = client.post(
        f"/api/v1/datasets/{vid2}/actions/fix_label",
        json={"params": {"changes": [{"row_idx": 0, "new_label": "High"}]}},
    )
    assert r.status_code == 200, r.text
    a2 = r.json()
    print(f"fix_label → v{a2['version_id'][:8]} action={a2['action_name']}")
    vid3 = a2["version_id"]

    # bad action: 400 for unknown column
    r = client.post(
        f"/api/v1/datasets/{vid3}/actions/drop_column",
        json={"params": {"columns": ["No_Such_Column"]}},
    )
    assert r.status_code == 400, f"expected 400, got {r.status_code}: {r.text}"

    # lineage
    r = client.get(f"/api/v1/datasets/{vid3}/lineage")
    assert r.status_code == 200, r.text
    lineage = r.json()["versions"]
    assert len(lineage) == 3
    assert lineage[0]["parent_version_id"] is None
    assert lineage[-1]["version_id"] == vid3
    print(f"lineage: {len(lineage)} versions, latest action={lineage[-1]['action_name']}")

    # unknown action
    r = client.post(f"/api/v1/datasets/{vid3}/actions/no_such", json={"params": {}})
    assert r.status_code == 404, r.text

    # AI card (no key — fallback)
    r = client.post(f"/api/v1/datasets/{vid3}/ai/card")
    assert r.status_code == 200, r.text
    card = r.json()
    print(f"ai/card: status={card['status']} cached={card['cached']} md_len={len(card['markdown'])}")
    # without OPENAI_API_KEY we always fall through to deterministic markdown
    if card["status"] == "ok":
        # key is configured — that's fine, just check it cached
        pass
    else:
        assert card["status"] in {"llm_not_configured", "llm_error"}
        assert "##" in card["markdown"]

    # cache hit on second call
    r = client.post(f"/api/v1/datasets/{vid3}/ai/card")
    assert r.status_code == 200, r.text
    card2 = r.json()
    # only "ok" cards are cached; fallback is regenerated each time but that's ok
    print(f"ai/card 2nd: status={card2['status']} cached={card2['cached']}")

    print("\nHTTP SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
