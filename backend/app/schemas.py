from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LabelCandidateOut(BaseModel):
    column: str
    score: float
    reason: str


class UploadResponse(BaseModel):
    version_id: str
    u1: dict[str, Any]
    detected_mode: str
    detected_label: str | None
    label_candidates: list[LabelCandidateOut]
    needs_confirmation: bool
    suggested_ignore_columns: list[str] = Field(default_factory=list)


class ConfigureRequest(BaseModel):
    label_column: str | None = None
    task_type: str | None = None  # "classification" | "regression" | "none"
    ignore_columns: list[str] | None = None
    target_distribution: dict[str, float] | None = None


class ConfigureResponse(BaseModel):
    version_id: str
    detected_mode: str
    label_column: str | None
    ignore_columns: list[str]
    target_distribution: dict[str, float] | None
    task_type: str


class AnalyzeRequest(BaseModel):
    epsilon_exact: float = 0.001
    epsilon_near: float = 0.05
    include_mahalanobis: bool = True
    sample_for_neighbors: int | None = None  # if None: full


class AnalyzeResponse(BaseModel):
    version_id: str
    status: str
    elapsed_ms: int
    metric_keys: list[str]
    warnings: list[str] = Field(default_factory=list)


# --- Actions ---


class ActionRequest(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class ActionResponse(BaseModel):
    version_id: str
    parent_version_id: str
    action_name: str
    elapsed_ms: int
    metric_keys: list[str]
    warnings: list[str] = Field(default_factory=list)
    diff: dict[str, Any] = Field(default_factory=dict)
    n_rows: int
    n_cols: int


class LineageItem(BaseModel):
    version_id: str
    parent_version_id: str | None
    action_name: str | None
    action_params: dict[str, Any] | None = None
    created_at: str | None
    n_rows: int
    n_cols: int
    n_features: int | None = None  # активные колонки (без ignore + label)
    key_metrics: dict[str, Any] = Field(default_factory=dict)
    # Версия лежит на текущем пути parent→child от current_version_id до root.
    # false для «осиротевших» веток, оставшихся после checkout + новый action.
    is_on_current_path: bool = False
    # Флаг текущей версии (та, на которую был сделан запрос).
    is_current: bool = False


class LineageResponse(BaseModel):
    versions: list[LineageItem]
    current_version_id: str
    origin_version_id: str


# --- Shadow model ---


class ShadowRequest(BaseModel):
    model: str = "logreg"     # "logreg" | "tree" | "catboost"
    cv_folds: int = 5         # 2..10, clipped server-side to min_class_count


# --- AI Dataset Card ---


class DatasetCardResponse(BaseModel):
    version_id: str
    markdown: str
    generated_at: str
    status: str  # "ok" | "llm_not_configured" | "llm_error"
    cached: bool
    error: str | None = None
    model: str | None = None
