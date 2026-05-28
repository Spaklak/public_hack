from __future__ import annotations

from typing import Any

from app.actions.base import ActionResult, bad_request, make_new_version, require_columns
from app.state import DatasetState


def apply(state: DatasetState, params: dict[str, Any]) -> ActionResult:
    """Soft-delete: add columns to `ignore_columns`, do not modify the DataFrame.

    Params:
      columns: list[str] — columns to ignore in subsequent analysis.
    """
    columns = params.get("columns")
    if not isinstance(columns, list) or not columns:
        bad_request("'columns' must be a non-empty list")

    columns = [str(c) for c in columns]
    require_columns(state, columns)

    if state.label_column and state.label_column in columns:
        bad_request(f"cannot drop label column '{state.label_column}'")

    new_ignore = list(dict.fromkeys([*state.ignore_columns, *columns]))
    df_new = state.df.copy(deep=False)

    new_state = make_new_version(
        state,
        df_new,
        action_name="drop_column",
        params={"columns": columns},
        ignore_overrides=new_ignore,
        extra_log={"soft_delete": True, "columns": columns},
    )
    return ActionResult(new_state=new_state, warnings=[], extra_log={"dropped_columns": columns})
