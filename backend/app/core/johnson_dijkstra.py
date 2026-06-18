"""Johnson's reweighting + Dijkstra — the honest "you don't need Bellman-Ford here" baseline.

On a *static, cycle-free* negative-weight graph, Johnson computes node potentials ``h`` (one BF from a
virtual source), reweights every edge to ``w' = w + h[u] - h[v] >= 0``, and then answers each query
with Dijkstra. This is exactly the regime where the proposed method is **not** expected to win, and it
marks the honest boundary of the contribution: it is included so the comparison is fair, not flattering.

The potential computation amortises across many queries on a fixed graph, so the runner may pass a
precomputed ``h`` to model the repeated-query regime. If a reachable negative cycle exists, the
potential BF detects it and the method reports undefined shortest paths just like Bellman-Ford.
"""

from __future__ import annotations

import numpy as np

from app.core import _kernels as K
from app.core.bellman_ford import init_state
from app.core.metrics import PhaseTimer, RunResult
from app.graph.graph import Graph


def compute_potentials(graph: Graph) -> tuple[np.ndarray | None, int]:
    """Johnson potentials ``h`` via BF from a virtual source (all vertices initialised to 0).

    Returns ``(h, attempts)``; ``h`` is ``None`` if a reachable negative cycle is detected.
    """
    h = np.zeros(graph.n, dtype=np.float64)
    pred = np.full(graph.n, -1, dtype=np.int32)
    attempts = 0
    for _ in range(max(graph.n - 1, 0)):
        a, r = K.full_pass(graph.tail, graph.head, graph.weight, h, pred)
        attempts += a
        if r == 0:
            break
    # Verification: any further relaxation => negative cycle.
    a, r = K.full_pass(graph.tail, graph.head, graph.weight, h, pred)
    attempts += a
    if r > 0:
        return None, attempts
    return h, attempts


def johnson_dijkstra(
    graph: Graph, source: int, potentials: np.ndarray | None = None
) -> RunResult:
    """Reweight with Johnson potentials, then run Dijkstra from ``source``.

    Pass ``potentials`` to reuse a precomputed ``h`` (amortised repeated-query regime); otherwise the
    one-time potential BF is timed into the ``static`` phase, honestly charging its cost.
    """
    timer = PhaseTimer()
    pot_attempts = 0
    if potentials is None:
        with timer.phase("static"):
            potentials, pot_attempts = compute_potentials(graph)
        if potentials is None:  # reachable negative cycle
            dist, pred = init_state(graph.n, source)
            res = RunResult(
                algorithm="johnson_dijkstra", source=source, dist=dist, pred=pred,
                attempts=pot_attempts, relaxations=0, passes=0, negative_cycle=True,
            )
            res.phase_times = timer.times
            return res

    h = potentials
    # Reweighted, provably non-negative edge weights.
    w_prime = graph.weight + h[graph.tail] - h[graph.head]
    w_prime = np.clip(w_prime, 0.0, None)  # guard tiny negatives from float error
    out_start, out_edges = graph.out_adjacency()

    dist_p, pred = init_state(graph.n, source)
    with timer.phase("convergence"):
        attempts = K.dijkstra_kernel(
            graph.tail, graph.head, w_prime, out_start, out_edges, dist_p, pred, source, graph.n
        )

    # Undo the reweighting to recover true distances; unreachable stay +inf.
    dist = dist_p.copy()
    reachable = np.isfinite(dist_p)
    dist[reachable] = dist_p[reachable] - h[source] + h[reachable]

    res = RunResult(
        algorithm="johnson_dijkstra", source=source, dist=dist, pred=pred,
        attempts=int(attempts) + pot_attempts, relaxations=int(reachable.sum()), passes=0,
        negative_cycle=False,
    )
    res.phase_times = timer.times
    return res
