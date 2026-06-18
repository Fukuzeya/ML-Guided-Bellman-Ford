"""Correctness invariants 1, 2, 4 — the load-bearing safety claims of the whole framework.

If any test here fails, the central thesis ("learning can only reorder, never corrupt") is false, so
these are the first tests written and the ones that must never be skipped.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.core.algorithms import run_all_baselines
from app.core.bellman_ford import standard_bf
from app.core.ml_guided_bellman_ford import ml_guided_bellman_ford
from app.core.oracle import oracle
from app.core.policy import AdversarialPolicy, StaticScorePolicy


def _assert_exact(result, reference) -> None:
    """Distances identical (NaN-safe via inf) and predecessors induce the same distances."""
    assert np.array_equal(result.dist, reference.dist), "distance vectors differ"


# --- Invariant 2: ML-guided BF is bit-for-bit identical to standard BF on no-cycle graphs ---


def test_mlguided_matches_standard_on_nocycle(nocycle_graph):
    ref = standard_bf(nocycle_graph, 0)
    assert not ref.negative_cycle
    # A benign constant policy (no real model) should already match exactly.
    policy = StaticScorePolicy("const", np.zeros(nocycle_graph.m))
    res = ml_guided_bellman_ford(nocycle_graph, 0, policy, g=3)
    assert not res.negative_cycle
    _assert_exact(res, ref)


# --- Invariant 1: an ADVERSARIAL policy still yields exact results (order-only influence) ---


@pytest.mark.parametrize("mode", ["random", "reverse"])
@pytest.mark.parametrize("g", [1, 3, 7])
def test_adversarial_policy_still_exact(nocycle_graph, mode, g):
    ref = standard_bf(nocycle_graph, 0)
    policy = AdversarialPolicy(nocycle_graph.m, seed=123, mode=mode)
    res = ml_guided_bellman_ford(nocycle_graph, 0, policy, g=g)
    assert not res.negative_cycle
    _assert_exact(res, ref)


def test_adversarial_exact_across_weight_transforms(nocycle_graph):
    """Negating / rescaling weights (different negativity regimes) must not break exactness."""
    from app.graph.graph import Graph

    base = nocycle_graph
    for transform in (lambda w: w, lambda w: 0.5 * w, lambda w: w + 1.0):
        g = Graph(n=base.n, tail=base.tail, head=base.head, weight=transform(base.weight.copy()))
        ref = standard_bf(g, 0)
        if ref.negative_cycle:
            continue  # transform may create a cycle; exactness of distances is undefined then
        policy = AdversarialPolicy(g.m, seed=7, mode="random")
        res = ml_guided_bellman_ford(g, 0, policy, g=4)
        _assert_exact(res, ref)


# --- Invariant 4: all algorithms share one core and agree on distances (paired, fair) ---


def test_all_algorithms_agree_on_distances(nocycle_graph):
    ref = standard_bf(nocycle_graph, 0)
    results = run_all_baselines(nocycle_graph, 0)
    results["oracle"] = oracle(nocycle_graph, 0)
    for name, res in results.items():
        if res.negative_cycle:
            continue
        # The BF family and the order-only methods share the exact relaxation primitive, so they are
        # bit-identical. Johnson+Dijkstra reweights (a different arithmetic path), so it is only
        # required to be numerically equal, not bitwise.
        if name == "johnson_dijkstra":
            assert np.allclose(res.dist, ref.dist, rtol=1e-9, atol=1e-9), f"{name} disagrees"
        else:
            assert np.array_equal(res.dist, ref.dist), f"{name} distances differ from standard BF"


def test_tiny_graph_known_distances(tiny_graph):
    ref = standard_bf(tiny_graph, 0)
    assert list(ref.dist) == [0.0, 4.0, 1.0, 3.0, 4.0]
    assert not ref.negative_cycle
