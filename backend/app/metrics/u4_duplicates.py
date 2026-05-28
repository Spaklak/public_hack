from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from app.config import DEFAULT_EPSILON_EXACT, DEFAULT_EPSILON_NEAR
from app.core.preprocess import build_matrix
from app.state import DatasetState


def _compute_full_duplicates(state: DatasetState) -> dict:
    """Полные совпадения по значениям (без расстояний, без OHE).

    Использует `pandas.DataFrame.duplicated(keep=False)` — это True для всех строк
    группы дубликатов, не только для повторных. Считаем два сценария:
      - with_ids:    учитываем все колонки (кроме label и явно ignored)
      - without_ids: исключаем колонки из U2.suspicious.id_like

    Дополнительно возвращаем до 10 групп без ID — для отображения.
    """
    df = state.df
    label = state.label_column
    ignore = set(state.ignore_columns or [])
    u2_susp = (state.metrics.get("U2") or {}).get("suspicious") or {}
    id_like = list(u2_susp.get("id_like") or [])

    all_cols = [c for c in df.columns if c not in ignore and c != label]
    cols_no_ids = [c for c in all_cols if c not in id_like]

    def _count(cols: list[str]) -> int:
        if not cols:
            return 0
        try:
            return int(df[cols].duplicated(keep=False).sum())
        except Exception:
            return 0

    with_ids = _count(all_cols)
    without_ids = _count(cols_no_ids)

    # Группы дубликатов без ID — индексы строк (до 10 групп, до 10 строк в каждой).
    groups: list[list[int]] = []
    if cols_no_ids and without_ids > 0:
        try:
            # groupby сохраняет исходный индекс строк
            grouped = df[cols_no_ids].groupby(list(cols_no_ids), dropna=False, sort=False).indices
            sized = [(idxs, len(idxs)) for idxs in grouped.values() if len(idxs) > 1]
            sized.sort(key=lambda kv: -kv[1])
            for idxs, _ in sized[:10]:
                groups.append([int(i) for i in list(idxs)[:10]])
        except Exception:
            # Fallback — без группировки, только счётчики.
            groups = []

    return {
        "with_ids": with_ids,
        "without_ids": without_ids,
        "id_like_columns": id_like,
        "groups_without_ids": groups,
        "n_cols_used_with_ids": len(all_cols),
        "n_cols_used_without_ids": len(cols_no_ids),
    }


def compute(
    state: DatasetState,
    epsilon_exact: float = DEFAULT_EPSILON_EXACT,
    epsilon_near: float = DEFAULT_EPSILON_NEAR,
    sample_for_neighbors: int | None = None,
) -> dict:
    df = state.df
    X, _ = build_matrix(df, label_col=state.label_column, ignore=state.ignore_columns)
    n = X.shape[0]

    if n < 2 or X.shape[1] == 0:
        state.extras["duplicate_score"] = np.zeros(n, dtype=np.float32)
        return {"empty": True, "n": n, "full_duplicates": _compute_full_duplicates(state)}

    if sample_for_neighbors and sample_for_neighbors < n:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=sample_for_neighbors, replace=False)
        nn = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=-1)
        nn.fit(X[idx])
        distances, neighbor_idx_in_sample = nn.kneighbors(X, n_neighbors=2)
        in_sample = np.zeros(n, dtype=bool)
        in_sample[idx] = True
        col = np.where(in_sample, 1, 0)
        rows = np.arange(n)
        min_dist = distances[rows, col]
        nearest_idx = idx[neighbor_idx_in_sample[rows, col]]
    else:
        nn = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=-1)
        nn.fit(X)
        distances, neighbor_idx = nn.kneighbors(X)
        # ВАЖНО: нельзя предполагать, что column 0 — сама точка. При наличии строк
        # с идентичными векторами фичей (типично после удаления признаков, когда
        # размерность падает до 2-3) sklearn может вернуть self в column 1, а
        # дубликат в column 0 — порядок при d=0 не гарантирован. Поэтому для
        # каждой строки берём первый column, где сосед != self.
        rows = np.arange(n)
        self_mask = neighbor_idx != rows[:, None]
        first_other = np.argmax(self_mask, axis=1)
        min_dist = distances[rows, first_other]
        nearest_idx = neighbor_idx[rows, first_other]

    sigma = float(np.median(min_dist) + 1e-9)
    duplicate_score = np.exp(-min_dist / max(sigma, 1e-9)).astype(np.float32)
    state.extras["duplicate_score"] = duplicate_score

    exact_mask = min_dist < epsilon_exact
    near_mask = (min_dist >= epsilon_exact) & (min_dist < epsilon_near)

    pair_rows = np.where(exact_mask | near_mask)[0]
    pair_rows_sorted = pair_rows[np.argsort(min_dist[pair_rows])]
    top_pairs = []
    seen_pairs: set[tuple[int, int]] = set()
    for i in pair_rows_sorted:
        j = int(nearest_idx[i])
        if j == int(i):
            # Defensive: пара со самим собой попасть сюда не должна, но если случилось
            # (sampled-ветка, угловой n=1, неожиданный output от sklearn) — пропускаем.
            continue
        key = (int(i), j) if i < j else (j, int(i))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        top_pairs.append({"idx_a": int(key[0]), "idx_b": int(key[1]), "distance": round(float(min_dist[i]), 6)})
        if len(top_pairs) >= 10:
            break

    hist, edges = np.histogram(duplicate_score, bins=20, range=(0.0, 1.0))
    return {
        "n": n,
        "sigma": round(sigma, 6),
        "exact_count": int(exact_mask.sum()),
        "near_count": int(near_mask.sum()),
        "top10_pairs": top_pairs,
        "duplicate_score_hist": {
            "counts": hist.astype(int).tolist(),
            "edges": [round(float(e), 4) for e in edges.tolist()],
        },
        "duplicate_score_mean": round(float(duplicate_score.mean()), 4),
        "duplicate_score_p99": round(float(np.percentile(duplicate_score, 99)), 4),
        "full_duplicates": _compute_full_duplicates(state),
    }
