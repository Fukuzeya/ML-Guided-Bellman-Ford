"""Leakage-prevention splits (paper §4.7).

* **Graph-disjoint**: train a policy on one terrain region and test on another (and reverse), so
  reported gains reflect transfer across genuinely different graphs, not memorisation.
* **Source-disjoint**: within one graph, the sources used to generate training labels are strictly
  excluded from the test sources, so a policy cannot win by memorising source-specific propagation.
"""

from __future__ import annotations

import numpy as np

from app.graph.graph import Graph


def source_disjoint(n: int, n_train: int, n_test: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """Disjoint train/test source vertex lists drawn from ``[0, n)``."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    train = perm[:n_train].tolist()
    test = perm[n_train : n_train + n_test].tolist()
    return [int(s) for s in train], [int(s) for s in test]


def stratified_sources(graph: Graph, k: int, seed: int = 0) -> list[int]:
    """Pick ``k`` sources stratified by reachable-set size so trivial and substantial runs both appear.

    Reachability is estimated cheaply by out-degree rank as a proxy bucket, then one source is drawn
    per bucket. Keeps the source sample from being dominated by tiny-reachability vertices.
    """
    rng = np.random.default_rng(seed)
    out_start, _ = graph.out_adjacency()
    outdeg = np.diff(out_start)
    order = np.argsort(outdeg)
    if graph.n <= k:
        return list(range(graph.n))
    buckets = np.array_split(order, k)
    return [int(rng.choice(b)) for b in buckets if len(b)]
