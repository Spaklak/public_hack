from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class DatasetState:
    version_id: str
    df: pd.DataFrame
    parquet_path: str
    file_meta: dict
    detected_mode: str
    label_column: str | None = None
    pred_column: str | None = None
    prob_columns: list[str] = field(default_factory=list)
    ignore_columns: list[str] = field(default_factory=list)
    target_distribution: dict[str, float] | None = None
    task_type: str = "classification"
    metrics: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
    parent_version_id: str | None = None
    action_name: str | None = None
    action_params: dict[str, Any] | None = None
    action_log: list[dict] = field(default_factory=list)
    ai_card_markdown: str | None = None
    ai_card_generated_at: str | None = None
    ai_card_status: str | None = None


STORE: dict[str, DatasetState] = {}
