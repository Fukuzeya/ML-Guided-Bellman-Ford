"""Property-based tests (Hypothesis) over the shared relaxation core.

These broaden the fixed fixtures into a search over graph shapes, looking for any counterexample to
the core guarantees: exactness under arbitrary guidance, an idempotent fixed point, and monotone
distance descent.
"""

from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.core import _kernels as K
from app.core.bellman_ford import init_state, standard_bf, verify_negative_cycle
from app.core.ml_guided_bellman_ford import ml_guided_bellman_ford
from app.core.policy import AdversarialPolicy, StaticScorePolicy
from app.graph.synthetic import GenSpec, make_graph

_settings = settings(
    max_examples=40,
    deadline=None,  # JIT warmup makes per-example timing noisy
    suppress_health_check=[HealthCheck.too_slow],
)


@_settings
@given(
    n=st.integers(min_value=5, max_value=120),
    density=st.floats(min_value=0.02, max_value=0.2),
    neg=st.floats(min_value=0.0, max_value=0.5),
    seed=st.integers(min_value=0, max_value=10_000),
    g=st.integers(min_value=0, max_value=6),
    mode=st.sampled_from(["random", "reverse"]),
)
def test_guided_equals_standard(n, density, neg, seed, g, mode):
    graph = make_graph(GenSpec(n=n, density=density, neg_fraction=neg, seed=seed))
    ref = standard_bf(graph, 0)
    if ref.negative_cycle:  # potential construction shouldn't, but guard anyway
        return
    res = ml_guided_bellman_ford(graph, 0, AdversarialPolicy(graph.m, seed=seed, mode=mode), g=g)
    assert not res.negative_cycle
    assert np.array_equal(res.dist, ref.dist)


@_settings
@given(
    n=st.integers(min_value=5, max_value=100),
    density=st.floats(min_value=0.02, max_value=0.2),
    neg=st.floats(min_value=0.0, max_value=0.5),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_fixed_point_is_idempotent(n, density, neg, seed):
    """Once converged (no reachable negative cycle), one more full pass relaxes nothing."""
    graph = make_graph(GenSpec(n=n, density=density, neg_fraction=neg, seed=seed))
    ref = standard_bf(graph, 0)
    if ref.negative_cycle:
        return
    assert not verify_negative_cycle(graph, ref.dist.copy(), ref.pred.copy())


@_settings
@given(
    n=st.integers(min_value=5, max_value=80),
    density=st.floats(min_value=0.03, max_value=0.2),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_distance_descent_is_monotone(n, density, seed):
    """A pass may only lower distances, never raise them."""
    graph = make_graph(GenSpec(n=n, density=density, neg_fraction=0.3, seed=seed))
    dist, pred = init_state(graph.n, 0)
    prev = dist.copy()
    for _ in range(5):
        K.full_pass(graph.tail, graph.head, graph.weight, dist, pred)
        assert np.all(dist <= prev + 1e-9)
        prev = dist.copy()


@_settings
@given(seed=st.integers(min_value=0, max_value=10_000), m=st.integers(min_value=1, max_value=50))
def test_order_does_not_change_fixed_point(seed, m):
    """Different per-pass orders reach the same fixed point on a no-cycle graph."""
    graph = make_graph(GenSpec(n=30, density=0.1, neg_fraction=0.3, seed=seed))
    ref = standard_bf(graph, 0)
    if ref.negative_cycle:
        return
    asc = StaticScorePolicy("asc", np.arange(graph.m, dtype=float))
    desc = StaticScorePolicy("desc", -np.arange(graph.m, dtype=float))
    r1 = ml_guided_bellman_ford(graph, 0, asc, g=2)
    r2 = ml_guided_bellman_ford(graph, 0, desc, g=2)
    assert np.array_equal(r1.dist, ref.dist)
    assert np.array_equal(r2.dist, ref.dist)
