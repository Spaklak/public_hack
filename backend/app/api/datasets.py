from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pandas as pd
import io
import re

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from app.api._common import ensure_state as _ensure_state, to_jsonable as _to_jsonable
from app.config import STORAGE_DIR
from app.core.detect import detect_mode_and_label
from app.core.io_utils import read_csv_bytes, save_parquet
from app.metrics.u8_outliers import compute_frozen_quartiles
from app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ConfigureRequest,
    ConfigureResponse,
    LabelCandidateOut,
    ShadowRequest,
    UploadResponse,
)
from app.services.pipeline import run_full, run_u1
from app.services.shadow import run_shadow
from app.state import STORE, DatasetState


router = APIRouter(prefix="/datasets", tags=["datasets"])
upload_router = APIRouter(tags=["datasets"])


def _suggest_ignore(df: pd.DataFrame) -> list[str]:
    """Эвристика для подсказки «эти колонки скорее всего ID — дропнуть?».

    Результат возвращается в UploadResponse.suggested_ignore_columns как
    рекомендация. В state.ignore_columns НЕ записывается — иначе бы такие
    колонки молча пропадали из U2 suspicious-чипов и пользователь не мог бы
    их подтвердить или отменить.
    """
    n = max(len(df), 1)
    out: list[str] = []
    for col in df.columns:
        s = df[col]
        if s.nunique(dropna=True) / n > 0.99 and (
            str(col).lower().endswith("_id") or str(col).lower() in {"id", "uuid", "row_id"}
        ):
            out.append(col)
    return out


@upload_router.post("/upload", response_model=UploadResponse)
async def upload_dataset(
    file: UploadFile = File(...),
    delimiter: str | None = Form(default=None),
    encoding: str = Form(default="utf-8"),
) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="file name missing")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")

    try:
        df = read_csv_bytes(data, delimiter=delimiter, encoding=encoding)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV parsing failed: {e}")

    version_id = uuid.uuid4().hex
    parquet_path = str(STORAGE_DIR / f"{version_id}.parquet")
    try:
        save_parquet(df, parquet_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"parquet save failed: {e}")

    detection = detect_mode_and_label(df)

    suggested = _suggest_ignore(df)
    state = DatasetState(
        version_id=version_id,
        df=df,
        parquet_path=parquet_path,
        file_meta={
            "name": file.filename,
            "size_bytes": len(data),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        },
        detected_mode=detection["mode"],
        label_column=detection["label"],
        pred_column=detection.get("pred"),
        prob_columns=detection.get("prob_cols", []) or [],
        # ignore_columns намеренно пустой: подсказки `suggested` отдаются
        # отдельно (UploadResponse.suggested_ignore_columns) и не считаются
        # «дропнутыми» до явного действия пользователя через drop_column.
        ignore_columns=[],
        target_distribution=None,
        task_type="classification" if detection["label"] else "none",
    )
    state.extras["outlier_bounds"] = compute_frozen_quartiles(
        df, ignore=[c for c in [detection["label"]] if c]
    )
    STORE[version_id] = state
    run_u1(state)

    return UploadResponse(
        version_id=version_id,
        u1=_to_jsonable(state.metrics["U1"]),
        detected_mode=detection["mode"],
        detected_label=detection["label"],
        label_candidates=[
            LabelCandidateOut(column=c.column, score=c.score, reason=c.reason)
            for c in detection.get("candidates", [])
        ],
        needs_confirmation=detection.get("needs_confirmation", False),
        suggested_ignore_columns=suggested,
    )


@router.post("/{version_id}/configure", response_model=ConfigureResponse)
def configure_dataset(version_id: str, body: ConfigureRequest) -> ConfigureResponse:
    state = _ensure_state(version_id)

    if body.label_column is not None:
        if body.label_column not in state.df.columns:
            raise HTTPException(status_code=400, detail=f"unknown column '{body.label_column}'")
        state.label_column = body.label_column
        state.detected_mode = "B"
    if body.ignore_columns is not None:
        for c in body.ignore_columns:
            if c not in state.df.columns:
                raise HTTPException(status_code=400, detail=f"unknown column '{c}'")
        state.ignore_columns = list(body.ignore_columns)
    if body.target_distribution is not None:
        state.target_distribution = body.target_distribution
    if body.task_type is not None:
        state.task_type = body.task_type

    run_u1(state)

    return ConfigureResponse(
        version_id=version_id,
        detected_mode=state.detected_mode,
        label_column=state.label_column,
        ignore_columns=state.ignore_columns,
        target_distribution=state.target_distribution,
        task_type=state.task_type,
    )


@router.post("/{version_id}/analyze", response_model=AnalyzeResponse)
def analyze_dataset(version_id: str, body: AnalyzeRequest | None = None) -> AnalyzeResponse:
    state = _ensure_state(version_id)
    body = body or AnalyzeRequest()

    result = run_full(
        state,
        epsilon_exact=body.epsilon_exact,
        epsilon_near=body.epsilon_near,
        include_mahalanobis=body.include_mahalanobis,
        sample_for_neighbors=body.sample_for_neighbors,
    )

    return AnalyzeResponse(
        version_id=version_id,
        status="done",
        elapsed_ms=result["elapsed_ms"],
        metric_keys=result["metric_keys"],
        warnings=result["warnings"],
    )


_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(name: str) -> str:
    """Конвертирует исходное имя файла в безопасное для Content-Disposition."""
    name = (name or "").strip()
    if not name:
        return "dataset"
    # Срежем расширение, оставим базу.
    base = name.rsplit(".", 1)[0]
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("_") or "dataset"
    return cleaned[:80]


@router.get("/{version_id}/download")
def download_dataset(
    version_id: str,
    format: str = Query(default="csv", pattern="^(csv|parquet)$"),
    apply_ignore: bool = Query(default=True),
):
    """Скачать текущую версию датасета. Версия определяется именно version_id,
    переданным в URL — поэтому фронт может явно отдать ту версию, что у него
    отображается, а не последнюю по lineage.

    Параметры:
      format       — csv (default) | parquet
      apply_ignore — true (default): исключить колонки из ignore_columns;
                     false: отдать df как есть.
    """
    state = _ensure_state(version_id)
    df = state.df
    if apply_ignore and state.ignore_columns:
        keep = [c for c in df.columns if c not in set(state.ignore_columns)]
        df = df[keep]

    base_name = _safe_filename((state.file_meta or {}).get("name") or "dataset")
    short = version_id[:8]
    filename = f"{base_name}_{short}.{format}"

    if format == "parquet":
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        buf.seek(0)
        media = "application/octet-stream"
    else:
        # CSV. utf-8-sig чтобы Excel корректно читал кириллицу.
        text = df.to_csv(index=False)
        buf = io.BytesIO(text.encode("utf-8-sig"))
        media = "text/csv; charset=utf-8"

    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    return StreamingResponse(buf, media_type=media, headers=headers)


@router.get("/{version_id}/eda")
def get_eda(version_id: str) -> dict:
    state = _ensure_state(version_id)
    payload = {
        "version_id": version_id,
        "detected_mode": state.detected_mode,
        "label_column": state.label_column,
        "task_type": state.task_type,
        "ignore_columns": state.ignore_columns,
        "metrics": state.metrics,
    }
    return _to_jsonable(payload)


@router.get("/{version_id}/status")
def get_status(version_id: str) -> dict:
    state = _ensure_state(version_id)
    return _to_jsonable({
        "version_id": version_id,
        "detected_mode": state.detected_mode,
        "label_column": state.label_column,
        "ignore_columns": state.ignore_columns,
        "metric_keys": list(state.metrics.keys()),
        "rows": int(len(state.df)),
        "columns": int(len(state.df.columns)),
    })


@router.post("/{version_id}/shadow")
def run_shadow_endpoint(version_id: str, body: ShadowRequest | None = None) -> dict:
    import time

    state = _ensure_state(version_id)
    if state.detected_mode != "B" or not state.label_column:
        raise HTTPException(
            status_code=400,
            detail="shadow is available only in mode B with a label column",
        )
    if "U1" not in state.metrics:
        raise HTTPException(status_code=400, detail="run /analyze first")

    body = body or ShadowRequest()
    if body.cv_folds < 2 or body.cv_folds > 20:
        raise HTTPException(status_code=400, detail="cv_folds must be in [2, 20]")
    if body.model not in {"logreg", "tree", "catboost"}:
        raise HTTPException(
            status_code=400,
            detail=f"unknown model '{body.model}' — allowed: logreg, tree, catboost",
        )

    start = time.time()
    shadow_payload = run_shadow(state, cv=body.cv_folds, model=body.model)
    elapsed_ms = int((time.time() - start) * 1000)
    status = shadow_payload.get("status") if isinstance(shadow_payload, dict) else None
    if status and status != "ok":
        # surface non-ok states (no_label, single_class, no_features, cv_failed, bad_model)
        return _to_jsonable(
            {
                "version_id": version_id,
                "elapsed_ms": elapsed_ms,
                "status": status,
                "shadow": shadow_payload,
            }
        )
    return _to_jsonable(
        {
            "version_id": version_id,
            "elapsed_ms": elapsed_ms,
            "status": "ok",
            "shadow": state.metrics.get("B.shadow"),
        }
    )
