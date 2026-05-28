from __future__ import annotations

import logging
import math
import warnings as _w

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

try:
    from sklearn.preprocessing import TargetEncoder  # sklearn ≥1.3

    HAS_TARGET_ENCODER = True
except ImportError:
    HAS_TARGET_ENCODER = False

from app.core.preprocess import classify_columns
from app.state import DatasetState


log = logging.getLogger(__name__)


HISTOGRAM_BINS = 20
TOP_HARDEST = 20
TOP_FEATURE_IMPORTANCE = 20
SHAP_SAMPLE_DEFAULT = 5000
SHAP_BACKGROUND = 200


def _histogram(values: np.ndarray, lo: float, hi: float) -> dict:
    counts, edges = np.histogram(values, bins=HISTOGRAM_BINS, range=(lo, hi))
    return {
        "counts": counts.astype(int).tolist(),
        "edges": [round(float(e), 4) for e in edges.tolist()],
    }


def _normalized_entropy(p: np.ndarray) -> np.ndarray:
    eps = 1e-12
    safe = np.clip(p, eps, 1.0)
    h = -(safe * np.log(safe)).sum(axis=1)
    k = p.shape[1]
    if k <= 1:
        return np.zeros(p.shape[0], dtype=np.float64)
    return h / math.log(k)


def _cv_metrics(y_true: np.ndarray, p_oof: np.ndarray) -> dict:
    y_pred = p_oof.argmax(axis=1)
    return {
        "folds": 5,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
    }


def _global_importance(
    shap_vals: np.ndarray | list[np.ndarray],
    feature_names: list[str],
    top_k: int = TOP_FEATURE_IMPORTANCE,
) -> list[dict]:
    if isinstance(shap_vals, list):
        stacked = np.stack([np.abs(s) for s in shap_vals], axis=0).mean(axis=0)
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            stacked = np.abs(arr).mean(axis=2)
        else:
            stacked = np.abs(arr)
    importance = stacked.mean(axis=0)
    order = np.argsort(-importance)
    out: list[dict] = []
    seen: set[str] = set()
    for idx in order:
        if idx >= len(feature_names):
            continue
        name = feature_names[idx]
        if name in seen:
            continue
        seen.add(name)
        out.append({"feature": name, "importance": round(float(importance[idx]), 6)})
        if len(out) >= top_k:
            break
    return out


def _row_top_features(
    row_idx: int,
    shap_vals: np.ndarray | list[np.ndarray],
    feature_names: list[str],
    sample_index: dict[int, int],
    top_k: int = 3,
) -> list[dict]:
    if row_idx not in sample_index:
        return []
    pos = sample_index[row_idx]
    if isinstance(shap_vals, list):
        agg = np.stack([np.abs(s[pos]) for s in shap_vals], axis=0).mean(axis=0)
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            agg = np.abs(arr[pos]).mean(axis=1)
        else:
            agg = np.abs(arr[pos])
    order = np.argsort(-agg)[:top_k]
    return [
        {"feature": feature_names[i], "contribution": round(float(agg[i]), 6)}
        for i in order
        if i < len(feature_names)
    ]


def _safe_shap(
    clf: LogisticRegression,
    X: np.ndarray,
    feature_names: list[str],
    sample_size: int,
    must_include: np.ndarray | None = None,
) -> tuple[np.ndarray | list[np.ndarray] | None, np.ndarray]:
    """Return (shap_values, sample_indices). On failure returns (None, [])."""
    try:
        import shap  # type: ignore

        rng = np.random.default_rng(42)
        n = X.shape[0]
        bg_n = min(SHAP_BACKGROUND, n)
        bg_idx = rng.choice(n, bg_n, replace=False)
        bg = X[bg_idx]
        sample_n = min(sample_size, n)
        random_idx = rng.choice(n, sample_n, replace=False)
        if must_include is not None and len(must_include) > 0:
            sample_idx = np.unique(np.concatenate([random_idx, must_include.astype(int)]))
        else:
            sample_idx = random_idx
        Xs = X[sample_idx]
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            explainer = shap.LinearExplainer(clf, bg, feature_perturbation="interventional")
            vals = explainer.shap_values(Xs)
        return vals, sample_idx
    except Exception as e:
        log.warning("SHAP failed: %s", e)
        return None, np.array([], dtype=int)


def _coef_importance(
    clf: LogisticRegression,
    feature_names: list[str],
    top_k: int = TOP_FEATURE_IMPORTANCE,
) -> list[dict]:
    coef = np.asarray(clf.coef_)
    if coef.ndim == 1:
        importance = np.abs(coef)
    else:
        importance = np.abs(coef).mean(axis=0)
    order = np.argsort(-importance)
    out: list[dict] = []
    for idx in order[:top_k]:
        if idx >= len(feature_names):
            continue
        out.append({"feature": feature_names[idx], "importance": round(float(importance[idx]), 6)})
    return out


MODEL_LOGREG = "logreg"
MODEL_TREE = "tree"          # RandomForest — нелинейный, без необходимости в scaling
MODEL_CATBOOST = "catboost"  # gradient boosting (с fallback на sklearn.GradientBoosting)

ALLOWED_MODELS = {MODEL_LOGREG, MODEL_TREE, MODEL_CATBOOST}


OHE_MAX_CATEGORIES = 30
OHE_MIN_FREQUENCY = 2


def _bool_to_int(X):
    """FunctionTransformer body: bool / object → numeric int8 (NaN → 0).

    SimpleImputer can't ingest bool dtype directly, so this is the bool branch's
    upstream step in the ColumnTransformer.
    """
    if isinstance(X, pd.DataFrame):
        return X.astype("float64").fillna(0.0).astype("int8").to_numpy()
    arr = np.asarray(X)
    if arr.dtype == bool:
        return arr.astype("int8")
    return np.nan_to_num(arr.astype("float64"), nan=0.0).astype("int8")


def _resolve_encoding(state: DatasetState, df_sub: pd.DataFrame) -> dict[str, list[str]]:
    """Group input columns by encoding strategy. Follows U7 recommendations
    where available, otherwise sensible defaults.

    Returns dict with keys: num, bool, cat_ohe, cat_target, cat_ord, drop.
    Text columns (per `classify_columns`) are not present in any bucket — they
    will fall under `remainder='drop'` of ColumnTransformer.
    """
    label = state.label_column
    ignore = set(state.ignore_columns or [])
    cols = [c for c in df_sub.columns if c != label and c not in ignore]
    typing = classify_columns(df_sub[cols])

    out: dict[str, list[str]] = {
        "num": list(typing.numeric),
        "bool": list(typing.bool_),
        "cat_ohe": [],
        "cat_target": [],
        "cat_ord": [],
        "drop": [],
    }

    u7 = (state.metrics or {}).get("U7") or {}
    u7_cols = u7.get("columns") or {}

    for c in typing.categorical:
        rec = (u7_cols.get(c) or {}).get("recommended_encoding")
        if rec == "drop_or_id":
            out["drop"].append(c)
        elif rec in ("label_ordered", "label"):
            out["cat_ord"].append(c)
        elif rec in ("target", "embedding") and HAS_TARGET_ENCODER:
            out["cat_target"].append(c)
        else:
            out["cat_ohe"].append(c)
    return out


def _build_preprocessor(enc: dict[str, list[str]]) -> ColumnTransformer | None:
    """ColumnTransformer for LogReg / RF / GB-fallback paths.

    - numeric → impute(median) + StandardScaler  (LogReg needs scaling; harmless for RF)
    - bool    → impute(most_frequent)            (already 0/1)
    - cat_ohe → impute(constant '__nan__') + OneHotEncoder(max_categories=30, min_frequency=2)
    - cat_ord → impute(constant '__nan__') + OrdinalEncoder
    - cat_target → impute(constant '__nan__') + TargetEncoder(cv=5)  — sklearn handles leak-free CV internally
    - drop_or_id и text → попадают под remainder='drop'
    """
    transformers: list[tuple] = []
    if enc["num"]:
        transformers.append((
            "num",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            enc["num"],
        ))
    if enc["bool"]:
        transformers.append((
            "bool",
            FunctionTransformer(
                _bool_to_int,
                validate=False,
                feature_names_out="one-to-one",
            ),
            enc["bool"],
        ))
    if enc["cat_ohe"]:
        transformers.append((
            "cat_ohe",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__nan__")),
                ("ohe", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    max_categories=OHE_MAX_CATEGORIES,
                    min_frequency=OHE_MIN_FREQUENCY,
                )),
            ]),
            enc["cat_ohe"],
        ))
    if enc["cat_ord"]:
        transformers.append((
            "cat_ord",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__nan__")),
                ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]),
            enc["cat_ord"],
        ))
    if enc["cat_target"] and HAS_TARGET_ENCODER:
        transformers.append((
            "cat_target",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__nan__")),
                ("te", TargetEncoder(cv=5, random_state=42)),
            ]),
            enc["cat_target"],
        ))

    if not transformers:
        return None

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0,
        verbose_feature_names_out=True,
    )


def _build_catboost_input(
    df_sub: pd.DataFrame, enc: dict[str, list[str]]
) -> tuple[pd.DataFrame, list[str]]:
    """CatBoost-native input: DataFrame + list of categorical column names.

    Numeric columns: stay numeric (CatBoost handles NaN natively).
    Bool + categorical columns (any U7 bucket): become categorical for CatBoost,
    NaN → '__nan__' string. drop_or_id и text — выкинуты.
    """
    keep_num = enc["num"]
    keep_cat = enc["bool"] + enc["cat_ohe"] + enc["cat_ord"] + enc["cat_target"]
    keep = keep_num + keep_cat
    X_df = df_sub[keep].copy()
    for c in keep_cat:
        col = X_df[c]
        if col.dtype == bool:
            X_df[c] = col.fillna(False).astype(int).astype(str)
        else:
            X_df[c] = col.astype("object").where(col.notna(), "__nan__").astype(str)
    return X_df, list(keep_cat)


def _build_estimator(model: str):
    """Final estimator (without preprocessing). Returns (estimator, backend_label).

    For 'catboost', requires the package — caller has already checked availability.
    """
    if model == MODEL_LOGREG:
        return (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="lbfgs",
                n_jobs=None,
            ),
            "logreg",
        )
    if model == MODEL_TREE:
        from sklearn.ensemble import RandomForestClassifier
        return (
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            "random_forest",
        )
    if model == MODEL_CATBOOST:
        from sklearn.ensemble import GradientBoostingClassifier
        return (
            GradientBoostingClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
            ),
            "gradient_boosting",
        )
    raise ValueError(f"unknown model: {model}")


from sklearn.base import BaseEstimator, ClassifierMixin


class CatBoostSklearnWrapper(ClassifierMixin, BaseEstimator):
    """Thin sklearn-compatible wrapper around CatBoostClassifier.

    Why this exists: `sklearn.base.clone()` (used by `cross_val_predict`) requires
    that every constructor argument is stored on the instance verbatim. CatBoost's
    own `__init__` reshapes `cat_features` internally, so cloning raises
    "constructor either does not set or modifies parameter cat_features". This
    wrapper stores all params plainly and delegates fit/predict to a fresh
    CatBoostClassifier instance.
    """

    def __init__(
        self,
        cat_features=None,
        iterations: int = 300,
        depth: int = 6,
        learning_rate: float = 0.05,
        random_seed: int = 42,
        auto_class_weights: str = "Balanced",
    ):
        self.cat_features = cat_features
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.random_seed = random_seed
        self.auto_class_weights = auto_class_weights

    def fit(self, X, y):
        from catboost import CatBoostClassifier  # type: ignore

        self._model = CatBoostClassifier(
            cat_features=self.cat_features,
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            random_seed=self.random_seed,
            verbose=False,
            auto_class_weights=self.auto_class_weights,
            thread_count=-1,
        )
        self._model.fit(X, y)
        self.classes_ = self._model.classes_
        return self

    def predict(self, X):
        return self._model.predict(X)

    def predict_proba(self, X):
        return self._model.predict_proba(X)

    @property
    def feature_importances_(self):
        return self._model.feature_importances_


def _make_catboost(cat_features: list[str]):
    return CatBoostSklearnWrapper(cat_features=cat_features or None)


def _clean_feature_names(names: list[str]) -> list[str]:
    """Strip ColumnTransformer prefixes (num__, cat_ohe__, ...) for nicer display."""
    prefixes = ("num__", "bool__", "cat_ohe__", "cat_ord__", "cat_target__")
    out: list[str] = []
    for n in names:
        for p in prefixes:
            if n.startswith(p):
                n = n[len(p):]
                break
        out.append(n)
    return out


def run_shadow(
    state: DatasetState,
    *,
    cv: int = 5,
    model: str = MODEL_LOGREG,
    shap_sample: int = SHAP_SAMPLE_DEFAULT,
) -> dict:
    if model not in ALLOWED_MODELS:
        return {"status": "bad_model", "error": f"unknown model '{model}'", "allowed": sorted(ALLOWED_MODELS)}

    if not state.label_column or state.label_column not in state.df.columns:
        return {"status": "no_label"}

    y_raw = state.df[state.label_column].astype("object")
    mask = y_raw.notna()
    df_sub = state.df.loc[mask].reset_index(drop=True)
    y_str = y_raw.loc[mask].astype(str).to_numpy()
    if y_str.size == 0:
        return {"status": "empty_label"}

    le = LabelEncoder()
    y_enc = le.fit_transform(y_str)
    classes = list(map(str, le.classes_))
    k_classes = len(classes)
    if k_classes < 2:
        return {"status": "single_class", "classes": classes}

    counts = pd.Series(y_str).value_counts()
    min_class = int(counts.min())
    requested_cv = max(2, int(cv))
    n_splits = max(2, min(requested_cv, min_class))
    if n_splits < 2:
        return {"status": "cv_failed", "error": "class has fewer than 2 samples"}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    enc = _resolve_encoding(state, df_sub)

    # Pick path:
    #   catboost (native) — DataFrame + cat_features=[names], CatBoost handles encoding internally.
    #   logreg / tree / catboost-fallback — sklearn Pipeline(preprocessor + estimator).
    catboost_available = False
    if model == MODEL_CATBOOST:
        try:
            import catboost  # noqa: F401
            catboost_available = True
        except ImportError:
            log.warning("catboost not installed — falling back to sklearn.GradientBoosting")

    if model == MODEL_CATBOOST and catboost_available:
        X_input, cat_features = _build_catboost_input(df_sub, enc)
        if X_input.shape[1] == 0:
            return {"status": "no_features"}
        feature_names = list(X_input.columns)
        clf_cv = _make_catboost(cat_features)
        clf_full = _make_catboost(cat_features)
        backend_label = "catboost"
        is_pipeline = False
    else:
        preprocessor = _build_preprocessor(enc)
        if preprocessor is None:
            return {"status": "no_features"}
        estimator_cv, backend_label = _build_estimator(model)
        estimator_full, _ = _build_estimator(model)
        steps_cv: list[tuple] = [("pre", preprocessor)]
        steps_full: list[tuple] = [("pre", preprocessor)]
        if model == MODEL_LOGREG:
            # Extra StandardScaler after the per-column preprocessor so OHE/target/ord
            # columns also reach the linear model on a comparable scale — without this
            # LogReg with default L2 struggles when one feature group dominates.
            steps_cv.append(("post_scale", StandardScaler(with_mean=False)))
            steps_full.append(("post_scale", StandardScaler(with_mean=False)))
        steps_cv.append(("clf", estimator_cv))
        steps_full.append(("clf", estimator_full))
        clf_cv = Pipeline(steps_cv)
        clf_full = Pipeline(steps_full)
        # Input: DataFrame trimmed of label / ignore (cols outside `enc` buckets like
        # text or drop_or_id remain in DataFrame but get dropped by remainder='drop').
        keep_cols = [c for c in df_sub.columns if c != state.label_column and c not in set(state.ignore_columns or [])]
        X_input = df_sub[keep_cols]
        feature_names = []  # filled after fit
        is_pipeline = True

    try:
        p_oof = cross_val_predict(clf_cv, X_input, y_enc, cv=skf, method="predict_proba", n_jobs=None)
    except Exception as e:
        return {"status": "cv_failed", "error": str(e), "model": backend_label}

    n = p_oof.shape[0]
    p_oof = np.clip(p_oof, 1e-9, 1.0)
    p_true = p_oof[np.arange(n), y_enc]
    p_err = 1.0 - p_true
    sorted_p = np.sort(p_oof, axis=1)
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    energy = _normalized_entropy(p_oof)
    y_pred = p_oof.argmax(axis=1)

    clf_full.fit(X_input, y_enc)

    if is_pipeline:
        pre_fitted = clf_full.named_steps["pre"]
        try:
            feature_names = _clean_feature_names(list(pre_fitted.get_feature_names_out()))
        except Exception:
            feature_names = []

    n_features = len(feature_names)
    hardest_order = np.argsort(-p_err)[:TOP_HARDEST]

    # Feature importance — branches per model family:
    #   logreg → SHAP LinearExplainer on transformed X (per-row breakdown).
    #   tree   → RandomForest.feature_importances_ (global).
    #   catboost (native) → CatBoost.feature_importances_ (global, names = original columns).
    #   catboost-fallback (GradientBoosting) → also feature_importances_ on pre-transformed X.
    if model == MODEL_LOGREG:
        # SHAP runs on the final linear model — feed it the X after pre+post_scale.
        X_for_shap = clf_full[:-1].transform(X_input)
        if not isinstance(X_for_shap, np.ndarray):
            X_for_shap = np.asarray(X_for_shap)
        shap_vals, shap_idx = _safe_shap(
            clf_full.named_steps["clf"], X_for_shap, feature_names, shap_sample,
            must_include=hardest_order,
        )
        if shap_vals is not None and len(shap_idx) > 0:
            global_importance = _global_importance(shap_vals, feature_names)
            fi_method = "shap_linear"
            sample_index = {int(orig): pos for pos, orig in enumerate(shap_idx.tolist())}
        else:
            global_importance = _coef_importance(clf_full.named_steps["clf"], feature_names)
            fi_method = "coef_abs_mean"
            sample_index = {}
    else:
        shap_vals = None
        shap_idx = np.array([], dtype=int)
        sample_index = {}
        final_est = clf_full.named_steps["clf"] if is_pipeline else clf_full
        importance = getattr(final_est, "feature_importances_", None)
        if importance is None:
            global_importance = []
        else:
            importance = np.asarray(importance, dtype=float)
            order = np.argsort(-importance)
            global_importance = []
            for idx in order[:TOP_FEATURE_IMPORTANCE]:
                if idx >= len(feature_names):
                    continue
                global_importance.append({
                    "feature": feature_names[idx],
                    "importance": round(float(importance[idx]), 6),
                })
        fi_method = "feature_importances_"

    top_hardest: list[dict] = []
    for row in hardest_order:
        row_i = int(row)
        top_hardest.append(
            {
                "idx": row_i,
                "p_err": round(float(p_err[row_i]), 4),
                "margin": round(float(margin[row_i]), 4),
                "energy": round(float(energy[row_i]), 4),
                "y_true": classes[int(y_enc[row_i])],
                "y_pred": classes[int(y_pred[row_i])],
                "p_max": round(float(p_oof[row_i].max()), 4),
                "top_features": _row_top_features(row_i, shap_vals, feature_names, sample_index)
                if shap_vals is not None
                else [],
            }
        )

    cv_metrics = _cv_metrics(y_enc, p_oof)
    cv_metrics["folds"] = n_splits
    cv_metrics["requested_folds"] = requested_cv

    def _stat(arr: np.ndarray) -> dict:
        return {
            "mean": round(float(arr.mean()), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
        }

    p_err_stats = _stat(p_err)
    p_err_stats["below_05"] = int((p_err < 0.5).sum())
    p_err_stats["above_05"] = int((p_err >= 0.5).sum())
    p_err_stats["above_085"] = int((p_err >= 0.85).sum())
    p_err_stats["histogram"] = _histogram(p_err, 0.0, 1.0)

    margin_stats = _stat(margin)
    margin_stats["histogram"] = _histogram(margin, 0.0, 1.0)

    energy_stats = _stat(energy)
    energy_stats["histogram"] = _histogram(energy, 0.0, 1.0)

    encoding_summary = {
        "num": len(enc["num"]),
        "bool": len(enc["bool"]),
        "cat_ohe": len(enc["cat_ohe"]),
        "cat_ord": len(enc["cat_ord"]),
        "cat_target": len(enc["cat_target"]),
        "drop": len(enc["drop"]),
        "native_cat_features": (len(enc["bool"]) + len(enc["cat_ohe"]) + len(enc["cat_ord"]) + len(enc["cat_target"]))
        if (model == MODEL_CATBOOST and catboost_available) else 0,
    }

    state.metrics["B.shadow"] = {
        "status": "ok",
        "model": model,
        "backend": backend_label,
        "classes": classes,
        "n_features": int(n_features),
        "n_samples": int(n),
        "cv": cv_metrics,
        "encoding": encoding_summary,
        "p_err": p_err_stats,
        "margin": margin_stats,
        "energy": energy_stats,
        "top_hardest": top_hardest,
        "feature_importance": {
            "method": fi_method,
            "global": global_importance,
            "sample_size": int(len(shap_idx)),
        },
    }
    state.extras["p_err"] = p_err.astype(float).tolist()
    state.extras["p_shadow"] = p_oof.astype(float).tolist()
    state.extras["shadow_class_labels"] = classes

    return state.metrics["B.shadow"]
