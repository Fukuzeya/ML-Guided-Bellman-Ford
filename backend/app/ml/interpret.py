"""Policy interpretability: "what did the learned schedule learn?"

Three complementary views (paper §4.8 / contribution 1):

* **Impurity importance** — fast, RF-native, but biased toward high-cardinality features.
* **Permutation importance** — model-agnostic, measures the drop in score when a feature is shuffled.
* **SHAP** — per-feature attribution of individual predictions, the most faithful explanation.

All are keyed by :data:`FEATURE_COLUMNS` so the dashboard can name the structural and state features
that drive the policy's ordering decisions.
"""

from __future__ import annotations

import numpy as np

from app.ml.features import FEATURE_COLUMNS


def impurity_importance(rf_model) -> dict[str, float]:
    """Mean impurity decrease per feature, averaged across a calibrated RF's underlying estimators."""
    estimators = _underlying_forests(rf_model)
    if not estimators:
        return {}
    imp = np.mean([est.feature_importances_ for est in estimators], axis=0)
    return _named(imp)


def permutation_importance_scores(policy, X: np.ndarray, y: np.ndarray, seed: int = 0, repeats: int = 3) -> dict[str, float]:
    """Drop in ROC-AUC when each feature column is permuted (model-agnostic)."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    if len(np.unique(y)) < 2 or X.shape[0] == 0:
        return {}
    base = roc_auc_score(y, policy.score(X))
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(y, policy.score(Xp)))
        out[j] = float(np.mean(drops))
    return _named(out)


def shap_summary(rf_model, X: np.ndarray, max_samples: int = 200) -> dict[str, float] | None:
    """Mean absolute SHAP value per feature for the RF (None if SHAP is unavailable)."""
    try:
        import shap
    except Exception:  # pragma: no cover
        return None
    forests = _underlying_forests(rf_model)
    if not forests or X.shape[0] == 0:
        return None
    sample = X[: min(max_samples, X.shape[0])]
    try:
        explainer = shap.TreeExplainer(forests[0])
        vals = explainer.shap_values(sample)
        arr = vals[1] if isinstance(vals, list) and len(vals) > 1 else vals
        mean_abs = np.abs(np.asarray(arr)).mean(axis=0)
        mean_abs = np.ravel(mean_abs)[: len(FEATURE_COLUMNS)]
        return _named(mean_abs)
    except Exception:  # pragma: no cover - SHAP can be finicky across versions
        return None


def _underlying_forests(calibrated_model) -> list:
    """Extract the base RandomForest estimators from a CalibratedClassifierCV wrapper."""
    forests = []
    for cc in getattr(calibrated_model, "calibrated_classifiers_", []):
        est = getattr(cc, "estimator", None)
        if est is not None and hasattr(est, "feature_importances_"):
            forests.append(est)
    if not forests and hasattr(calibrated_model, "feature_importances_"):
        forests = [calibrated_model]
    return forests


def _named(values: np.ndarray) -> dict[str, float]:
    n = min(len(values), len(FEATURE_COLUMNS))
    return {FEATURE_COLUMNS[i]: float(values[i]) for i in range(n)}
