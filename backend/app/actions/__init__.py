from __future__ import annotations

from typing import Any, Callable

from app.actions import (
    apply_encoding,
    balance_classes,
    drop_column,
    drop_outliers,
    fill_missing,
    filter_quality,
    fix_label,
    remove_duplicates,
)
from app.actions.base import ActionResult
from app.state import DatasetState


ActionFn = Callable[[DatasetState, dict[str, Any]], ActionResult]


ACTIONS: dict[str, ActionFn] = {
    "drop_column": drop_column.apply,
    "fill_missing": fill_missing.apply,
    "remove_duplicates": remove_duplicates.apply,
    "filter_quality": filter_quality.apply,
    "fix_label": fix_label.apply,
    "drop_outliers": drop_outliers.apply,
    "apply_encoding": apply_encoding.apply,
    "balance_classes": balance_classes.apply,
}


def get_action(name: str) -> ActionFn | None:
    return ACTIONS.get(name)


__all__ = ["ACTIONS", "ActionResult", "get_action"]
