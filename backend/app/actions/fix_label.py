from __future__ import annotations

from typing import Any

from app.actions.base import ActionResult, bad_request, make_new_version, require_label
from app.state import DatasetState


def apply(state: DatasetState, params: dict[str, Any]) -> ActionResult:
    """Change labels for specific rows.

    Params:
      changes: list[{"row_idx": int, "new_label": str}]
    """
    label = require_label(state)
    changes = params.get("changes")
    if not isinstance(changes, list) or not changes:
        bad_request("'changes' must be a non-empty list")

    n = len(state.df)
    classes = state.df[label].dropna().astype(str).unique().tolist()

    normalized: list[dict] = []
    for ch in changes:
        if not isinstance(ch, dict):
            bad_request("each change must be an object")
        idx = ch.get("row_idx")
        new_label = ch.get("new_label")
        if not isinstance(idx, int):
            bad_request("'row_idx' must be int")
        if not (0 <= idx < n):
            bad_request(f"row_idx {idx} out of range [0, {n})")
        if new_label is None:
            bad_request("'new_label' is required")
        new_label = str(new_label)
        normalized.append({"row_idx": idx, "new_label": new_label})

    df_new = state.df.copy()
    audit: list[dict] = []
    new_labels_seen: set[str] = set()
    for ch in normalized:
        i = ch["row_idx"]
        new_label = ch["new_label"]
        old_label = df_new.at[i, label]
        old_str = None if old_label is None or (hasattr(old_label, "__len__") is False and old_label != old_label) else str(old_label)
        df_new.at[i, label] = new_label
        audit.append({"row_idx": i, "old": old_str, "new": new_label})
        new_labels_seen.add(new_label)

    warnings: list[str] = []
    unknown_classes = sorted(c for c in new_labels_seen if c not in classes)
    if unknown_classes:
        warnings.append(f"introduced new class(es): {unknown_classes}")

    new_state = make_new_version(
        state,
        df_new,
        action_name="fix_label",
        params={"changes": normalized},
        extra_log={"changes": audit},
    )
    return ActionResult(
        new_state=new_state,
        warnings=warnings,
        extra_log={"changes_count": len(audit), "new_classes": unknown_classes},
    )
