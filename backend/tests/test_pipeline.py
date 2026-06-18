"""Integration tests for the P2/P3 stack: features, training, guided inference, stats, characterisation.

These keep the heavier machinery honest without re-running a full sweep: a trained policy must preserve
exactness, the feature matrix must have the declared shape, the paired statistics must be well formed,
and the consistent/inconsistent airspace contrast must hold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.bellman_ford import standard_bf
from app.experiments.stats import holm_bonferroni, paired_comparison
from app.graph.negcycle_characterise import characterise
from app.graph.synthetic import GenSpec, make_graph
from app.ml.features import FEATURE_COLUMNS, N_FEATURES, FeatureProvider
from app.ml.inference import guided_run
from app.ml.labels import order_invariant_labels
from app.ml.train import train_from_graphs


def _train_small():
    pairs = []
    for seed in range(3):
        g = make_graph(GenSpec(n=60, density=0.07, neg_fraction=0.3, seed=seed))
        for s in (0, 5):
            pairs.append((g, s))
    return train_from_graphs(pairs, g=3, rounds=1, seed=0)


def test_feature_matrix_shape():
    g = make_graph(GenSpec(n=50, density=0.08, neg_fraction=0.3, seed=1))
    provider = FeatureProvider(g)
    provider.prepare()
    dist = np.full(g.n, np.inf)
    dist[0] = 0.0
    mat = provider.features(0, 0.0, 0, dist)
    assert mat.shape == (g.m, N_FEATURES)
    assert len(FEATURE_COLUMNS) == N_FEATURES


def test_trained_policy_preserves_exactness():
    trained = _train_small()
    g = make_graph(GenSpec(n=90, density=0.05, neg_fraction=0.35, seed=999))
    ref = standard_bf(g, 0)
    for pol in (trained.lr, trained.rf):
        res = guided_run(g, 0, pol, g=3)
        assert not res.negative_cycle
        assert np.array_equal(res.dist, ref.dist), f"{pol.name} broke exactness"
    # The model carries genuine signal (well above chance).
    assert trained.metrics["rf"]["roc_auc"] > 0.6


def test_order_invariant_labels_present():
    g = make_graph(GenSpec(n=40, density=0.1, neg_fraction=0.3, seed=3))
    labels = order_invariant_labels(g, 0)
    assert labels is not None
    assert labels.shape == (g.m,)
    assert labels.sum() > 0  # some edges are tight on the shortest-path tree


def test_holm_bonferroni_monotone():
    raw = [0.001, 0.04, 0.5]
    adj = holm_bonferroni(raw)
    assert all(a >= r for a, r in zip(adj, raw))
    assert all(0.0 <= a <= 1.0 for a in adj)


def test_paired_comparison_runs():
    # Two algorithms over shared instances; proposed strictly better on a synthetic metric.
    rows = []
    for gid in range(5):
        rows.append({"graph_id": "g", "source": gid, "algorithm": "mlbf_rf", "attempts": 10 + gid})
        rows.append({"graph_id": "g", "source": gid, "algorithm": "standard_bf", "attempts": 100 + gid})
    df = pd.DataFrame(rows)
    out = paired_comparison(df, "attempts", "mlbf_rf", ["standard_bf"])
    assert out.iloc[0]["proposed_better_median"]
    assert "p_holm" in out.columns


def test_airspace_consistent_vs_inconsistent():
    res = characterise("nyanga", seed=2, n_sources=15)
    assert res["consistent"]["defined_solution_fraction"] == 1.0
    assert not res["consistent"]["has_negative_cycle"]
    assert res["inconsistent"]["has_negative_cycle"]
    assert res["inconsistent"]["defined_solution_fraction"] < 1.0
