"""Label generation for the productivity-prediction task.

Two label schemes (paper §3.8), both reported:

* **On-policy** — produced by the core during a guided run (``collect_labels=True``): for each edge at
  each pass, 1 iff that relaxation improved a distance *under the schedule actually deployed*. This is
  the training signal, free of train/inference distribution mismatch.
* **Order-invariant** — 1 iff the edge is tight on a shortest-path tree at the exact final distances
  (``dist[u] + w == dist[v]``). Independent of relaxation order, it supports cross-graph transfer
  analysis: a policy that predicts tightness should generalise across instances.
"""

from __future__ import annotations

import numpy as np

from app.core.bellman_ford import standard_bf
from app.graph.graph import Graph


def order_invariant_labels(graph: Graph, source: int, tol: float = 1e-9) -> np.ndarray | None:
    """Per-edge tightness labels at the exact distances. ``None`` if a reachable cycle leaves them undefined."""
    res = standard_bf(graph, source)
    if res.negative_cycle:
        return None
    dist = res.dist
    finite = np.isfinite(dist[graph.tail])
    tight = np.zeros(graph.m, dtype=np.int8)
    lhs = np.where(finite, dist[graph.tail] + graph.weight, np.inf)
    tight[finite] = (np.abs(lhs[finite] - dist[graph.head][finite]) <= tol).astype(np.int8)
    return tight
