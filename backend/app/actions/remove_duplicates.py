from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors

from app.actions.base import ActionResult, bad_request, make_new_version
from app.config import DEFAULT_EPSILON_EXACT
from app.core.preprocess import build_matrix
from app.state import DatasetState


def apply(state: DatasetState, params: dict[str, Any]) -> ActionResult:
    """Remove duplicate rows.

    Params:
      mode: "knn" (default) — near-duplicate detection in normalized feature space.
            "exact" — pandas-based equality on a chosen set of columns
                      (no normalization, no kNN). Used by the «Полные совпадения»
                      block in U4.
      epsilon: float — kNN distance threshold (default DEFAULT_EPSILON_EXACT).
               Used only in mode="knn".
      columns: list[str] | None — explicit columns to compare in mode="exact".
               If None, uses all columns except label and ignored.
      keep: "first" (default) — which row in a duplicate group to keep.
    """
    mode = str(params.get("mode", "knn"))
    keep = str(params.get("keep", "first"))
    if keep != "first":
        bad_request("only keep='first' is supported in this iteration")
    if mode not in ("knn", "exact"):
        bad_request(f"unknown mode={mode!r} (expected 'knn' or 'exact')")

    df = state.df
    if len(df) < 2:
        bad_request("dataset too small for duplicate removal")

    if mode == "exact":
        cols_param = params.get("columns")
        if cols_param is None:
            ignore = set(state.ignore_columns or [])
            cols = [c for c in df.columns if c not in ignore and c != state.label_column]
        else:
            cols = [str(c) for c in cols_param]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                bad_request(f"unknown columns: {missing}")
        if not cols:
            bad_request("no columns to compare (ignore_columns / label cover all?)")

        # keep="first" — drop повторы, оставляя первый экземпляр группы.
        to_drop = df[cols].duplicated(keep="first").to_numpy()
        n_removed = int(to_drop.sum())
        if n_removed == 0:
            bad_request("no exact duplicates over selected columns")
        df_new = df.loc[~to_drop].reset_index(drop=True)

        new_state = make_new_version(
            state,
            df_new,
            action_name="remove_duplicates",
            params={"mode": "exact", "columns": cols, "keep": keep},
            extra_log={"removed_rows": n_removed, "mode": "exact", "n_cols": len(cols)},
        )
        return ActionResult(
            new_state=new_state,
            warnings=[],
            extra_log={"removed_rows": n_removed, "mode": "exact"},
        )

    # mode == "knn" — поведение по умолчанию: kNN на нормализованных фичах.
    epsilon = float(params.get("epsilon", DEFAULT_EPSILON_EXACT))

    X, _ = build_matrix(df, label_col=state.label_column, ignore=state.ignore_columns)
    if X.shape[1] == 0:
        bad_request("no features available to compute duplicates (drop ignore_columns?)")

    nn = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=-1)
    nn.fit(X)
    distances, neighbor_idx = nn.kneighbors(X)
    # Защита от self-match: при идентичных строках sklearn может вернуть self в
    # column 1, а дубликат в column 0. Берём первый column, где сосед != self.
    n = X.shape[0]
    rows = np.arange(n)
    self_mask = neighbor_idx != rows[:, None]
    first_other = np.argmax(self_mask, axis=1)
    min_dist = distances[rows, first_other]
    nearest = neighbor_idx[rows, first_other]

    # Drop the later index of every duplicate pair.
    to_drop = np.zeros(n, dtype=bool)
    for i in range(n):
        if min_dist[i] < epsilon:
            j = int(nearest[i])
            if j < i and not to_drop[j]:
                to_drop[i] = True

    n_removed = int(to_drop.sum())
    if n_removed == 0:
        bad_request(f"no exact duplicates within epsilon={epsilon}")

    df_new = df.loc[~to_drop].reset_index(drop=True)

    new_state = make_new_version(
        state,
        df_new,
        action_name="remove_duplicates",
        params={"mode": "knn", "epsilon": epsilon, "keep": keep},
        extra_log={"removed_rows": n_removed, "epsilon": epsilon, "mode": "knn"},
    )
    return ActionResult(
        new_state=new_state,
        warnings=[],
        extra_log={"removed_rows": n_removed, "mode": "knn"},
    )
