from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from app.core.preprocess import build_matrix
from app.state import DatasetState


def _isolation_forest_score(
    X: np.ndarray,
    n_estimators: int = 200,
    contamination: str | float = "auto",
    random_state: int = 42,
) -> np.ndarray:
    """Возвращает per-row anomaly score, нормированный на p99.

    Чем выше score, тем аномальнее объект. Score > 1.0 значит «выше 99-го
    перцентиля среди всех точек», т.е. кандидат на ручную проверку.
    """
    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X)
    # score_samples: чем выше — тем «нормальнее»; инвертируем для интуитивного
    # «выше = аномальнее».
    raw = -iso.score_samples(X)
    # Сдвигаем в [0, +∞), нормируем на размах до p99, чтобы значение 1.0
    # совпадало с границей «топ-1% аномалий».
    lo = float(np.min(raw))
    p99 = float(np.percentile(raw, 99))
    span = max(p99 - lo, 1e-9)
    return ((raw - lo) / span).astype(np.float64)


def compute(state: DatasetState, include_mahalanobis: bool = True) -> dict:
    """IsolationForest-based anomaly detection.

    Параметр `include_mahalanobis` сохранён для обратной совместимости с
    pipeline / API — теперь он включает/выключает IsolationForest.
    """
    if not include_mahalanobis:
        return {"status": "disabled"}

    df = state.df
    X, _ = build_matrix(df, label_col=state.label_column, ignore=state.ignore_columns)
    if X.shape[0] < 5 or X.shape[1] == 0:
        return {"status": "not_enough_data"}

    try:
        score = _isolation_forest_score(X.astype(np.float64))
    except Exception as e:
        return {"status": "isolation_forest_failed", "error": str(e)}

    state.extras["if_score"] = score.astype(np.float32)
    # Подчистим возможный устаревший artefact от прежней реализации.
    state.extras.pop("mahalanobis", None)

    s_clipped = np.clip(score, 0.0, 1.0)
    s_hist, s_edges = np.histogram(s_clipped, bins=20, range=(0.0, 1.0))
    result: dict = {
        "if_score": {
            "mean": round(float(np.mean(score)), 4),
            "p90": round(float(np.percentile(score, 90)), 4),
            "p99": round(float(np.percentile(score, 99)), 4),
            "histogram": {
                "counts": s_hist.astype(int).tolist(),
                "edges": [round(float(e), 4) for e in s_edges.tolist()],
            },
        }
    }

    # Top-20 объектов по убыванию IF-score.
    # score > 1.0 означает «выше 99-го перцентиля» = приоритет на разбор.
    top_idx = np.argsort(-score)[:20]
    label = state.label_column
    y_series = df[label].astype(str) if (label and label in df.columns) else None
    result["top_anomalies"] = [
        {
            "idx": int(i),
            "score": round(float(score[i]), 4),
            "label": (str(y_series.iloc[i]) if y_series is not None else None),
        }
        for i in top_idx
    ]
    return result
