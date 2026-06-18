"""Offline oracle ordering — the upper bound on achievable benefit.

The oracle is not deployable: it first computes the exact distances (an offline full Bellman-Ford),
then orders edges by the final distance of their tail. Relaxing edges in non-decreasing tail-distance
order propagates every shortest path in a single sweep, so the guided phase converges in essentially
one pass. Its measured work is therefore the best any ordering policy could achieve, which lets the
study separate *"ordering cannot help on this instance"* (oracle ≈ standard BF) from *"the learned
policy failed to find the good order"* (policy ≫ oracle). The offline cost of computing the order is
recorded separately and excluded from the bound, by design.
"""

from __future__ import annotations

import numpy as np

from app.core.bellman_ford import standard_bf
from app.core.metrics import RunResult
from app.core.ml_guided_bellman_ford import ml_guided_bellman_ford
from app.core.policy import StaticScorePolicy
from app.graph.graph import Graph


def oracle(graph: Graph, source: int, g: int = 1) -> RunResult:
    """Run the proposed framework with the perfect (offline-derived) edge order.

    If the instance has a reachable negative cycle, distances are undefined, so the oracle simply
    reports the cycle (no meaningful order exists). Otherwise it relaxes in the ideal order and
    reports its (lower-bound) work.
    """
    offline = standard_bf(graph, source)
    if offline.negative_cycle:
        offline.algorithm = "oracle"
        offline.extra["offline_attempts"] = offline.attempts
        return offline

    # Score = -dist[tail]: edges whose tail is closest to the source relax first. Unreachable tails
    # (dist = +inf) score -inf and sort last, where they do no useful work anyway.
    tail_dist = offline.dist[graph.tail]
    scores = -np.where(np.isfinite(tail_dist), tail_dist, np.inf)
    policy = StaticScorePolicy("oracle", scores)

    res = ml_guided_bellman_ford(graph, source, policy, g=g, feature_provider=None)
    res.algorithm = "oracle"
    # Record the offline ordering cost honestly, kept out of the deployed-work bound.
    res.extra["offline_attempts"] = offline.attempts
    return res
