"""Train and compare the Logistic-Regression and Random-Forest relaxation policies.

The pipeline (paper §3.8, §4.5):

1. **On-policy data collection.** Productivity is not intrinsic to an edge — it depends on the
   distance state the schedule induces — so labels are gathered by *running the guided schedule* and
   recording, per edge per pass, whether that relaxation improved a distance. Collection iterates
   DAgger-style: round 0 uses a cheap bootstrap order; later rounds use the model trained so far, so
   the training distribution converges to the deployed one.
2. **Training.** LR (standardised, linear — cheap inference, suits onboard hardware) and RF (non-linear
   interactions, interpretable importances) are tuned by small cross-validated grids, fit with
   balanced class weights, then probability-calibrated so scores are usable as priorities.
3. **Selection** weighs predictive quality against measured inference cost, since a marginally better
   but slower model can yield worse net runtime.

A trained model is wrapped as a :class:`ModelPolicy`, which is a drop-in :class:`~app.core.policy.Policy`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.ml_guided_bellman_ford import ml_guided_bellman_ford
from app.core.policy import StaticScorePolicy
from app.graph.graph import Graph
from app.ml.features import FeatureProvider
from app.ml.imbalance import balanced_resample, imbalance_ratio


class ModelPolicy:
    """Wraps a trained classifier as an edge-ordering policy (batched, per-pass inference)."""

    def __init__(self, name: str, model) -> None:
        self.name = name
        self.model = model

    def score(self, features: np.ndarray) -> np.ndarray:
        if features.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        # Probability of being a productive relaxation = relax-early priority.
        return self.model.predict_proba(features)[:, 1].astype(np.float64)


@dataclass
class TrainedPolicies:
    """The trained LR and RF policies plus their reported metrics."""

    lr: ModelPolicy
    rf: ModelPolicy
    metrics: dict = field(default_factory=dict)


def _bootstrap_policy(graph: Graph) -> StaticScorePolicy:
    """Cheap round-0 schedule: relax more-negative edges first (a sensible non-learned prior)."""
    return StaticScorePolicy("bootstrap", -graph.weight)


def collect_training_data(
    graphs_sources: list[tuple[Graph, int]],
    g: int = 4,
    rounds: int = 2,
    policy=None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Gather ``(X, y)`` of per-edge features and on-policy productivity labels.

    For each ``(graph, source)`` the guided schedule is executed with ``record=True`` so the feature
    matrix of every pass is captured alongside the core's on-policy labels for that pass.
    """
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for graph, source in graphs_sources:
        if graph.m == 0:
            continue
        provider = FeatureProvider(graph, record=True)
        pol = policy if policy is not None else _bootstrap_policy(graph)
        res = ml_guided_bellman_ford(
            graph, source, pol, g=g, feature_provider=provider, collect_labels=True
        )
        labels = res.extra.get("labels", [])
        for pass_idx, feat in enumerate(provider.recorded):
            if pass_idx < len(labels):
                X_parts.append(feat)
                y_parts.append(labels[pass_idx].astype(np.int8))
    if not X_parts:
        return np.empty((0, 0)), np.empty((0,), dtype=np.int8)
    return np.vstack(X_parts), np.concatenate(y_parts)


def _eval(model, X, y) -> dict:
    """Held-out predictive metrics under class imbalance."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    out = {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    out["roc_auc"] = float(roc_auc_score(y, proba)) if len(np.unique(y)) > 1 else float("nan")
    return out


def train_policies(
    X: np.ndarray, y: np.ndarray, seed: int = 0, resample: bool = True
) -> TrainedPolicies:
    """Train, calibrate, and evaluate the LR and RF policies on ``(X, y)``."""
    ratio = imbalance_ratio(y)
    if resample:
        Xb, yb = balanced_resample(X, y, seed=seed)
    else:
        Xb, yb = X, y

    # A held-out split (train/validation) for honest metric reporting.
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(yb))
    cut = int(0.8 * len(yb))
    tr, va = idx[:cut], idx[cut:]
    Xtr, ytr, Xva, yva = Xb[tr], yb[tr], Xb[va], yb[va]

    # --- Logistic Regression (standardised, linear) ---
    lr_grid = GridSearchCV(
        Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(
            max_iter=1000, class_weight="balanced"))]),
        {"clf__C": [0.1, 1.0, 10.0]},
        scoring="roc_auc", cv=3, n_jobs=1,
    ).fit(Xtr, ytr)
    lr_cal = CalibratedClassifierCV(lr_grid.best_estimator_, method="sigmoid", cv=3).fit(Xtr, ytr)

    # --- Random Forest (non-linear, interpretable) ---
    rf_grid = GridSearchCV(
        RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1),
        {"n_estimators": [80], "max_depth": [None, 12], "min_samples_split": [2, 8]},
        scoring="roc_auc", cv=3, n_jobs=1,
    ).fit(Xtr, ytr)
    rf_cal = CalibratedClassifierCV(rf_grid.best_estimator_, method="isotonic", cv=3).fit(Xtr, ytr)

    rf_policy = ModelPolicy("rf", rf_cal)
    lr_policy = ModelPolicy("lr", lr_cal)

    # Interpretability (objective 1): which features drive the policy, grouped by family. Permutation
    # importance is model-agnostic (drop in held-out AUC when a column is shuffled); impurity importance
    # is the RF-native view. Both are keyed by feature name; the family map lets the UI colour them.
    from app.ml.features import FEATURE_FAMILIES
    from app.ml.interpret import impurity_importance, permutation_importance_scores

    metrics = {
        "imbalance_ratio": ratio,
        "n_samples": int(len(y)),
        "positive_rate": float((y == 1).mean()) if len(y) else 0.0,
        "lr": _eval(lr_cal, Xva, yva),
        "rf": _eval(rf_cal, Xva, yva),
        "lr_best_params": lr_grid.best_params_,
        "rf_best_params": rf_grid.best_params_,
        "importance": {
            "permutation": permutation_importance_scores(rf_policy, Xva, yva, seed=seed),
            "impurity": impurity_importance(rf_cal),
        },
        "feature_families": FEATURE_FAMILIES,
    }
    return TrainedPolicies(lr=lr_policy, rf=rf_policy, metrics=metrics)


def train_from_graphs(
    graphs_sources: list[tuple[Graph, int]], g: int = 4, rounds: int = 2, seed: int = 0
) -> TrainedPolicies:
    """End-to-end: DAgger-style on-policy collection over ``rounds``, then train and evaluate.

    Round 0 collects under the bootstrap order; each later round re-collects under the RF policy
    trained in the previous round, moving the training distribution toward the deployed one.
    """
    policy = None
    trained: TrainedPolicies | None = None
    X_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    for r in range(max(rounds, 1)):
        X, y = collect_training_data(graphs_sources, g=g, policy=policy, seed=seed + r)
        if X.size == 0:
            break
        X_all.append(X)
        y_all.append(y)
        trained = train_policies(np.vstack(X_all), np.concatenate(y_all), seed=seed)
        policy = trained.rf  # next round is on-policy w.r.t. the current RF
    if trained is None:
        raise ValueError("no training data collected (graphs may be empty or trivially converged)")
    return trained
