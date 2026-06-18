"""Naive Dijkstra — a teaching baseline that is *wrong* on negative-weight graphs.

Dijkstra assumes non-negative edges: once a vertex is popped from the priority queue it is treated as
final. On the energy-aware routing graph, where descents and tailwinds give energy back (negative
edges), a cheaper path can appear *after* a vertex has been finalised — and Dijkstra can never revisit
it. The result is silently sub-optimal distances at exactly those vertices.

This is implemented deliberately so the demo can show, on the real terrain, *where* Dijkstra gets the
answer wrong and why Bellman-Ford (and therefore our guided method) is the correct tool. It is never
used as a correct baseline; :func:`naive_dijkstra` is dispatched only by the interactive method runner.
"""

from __future__ import annotations

import heapq

import numpy as np

from app.core.bellman_ford import init_state
from app.core.metrics import PhaseTimer, RunResult
from app.graph.graph import Graph


def naive_dijkstra(graph: Graph, source: int) -> RunResult:
    """Standard binary-heap Dijkstra with a finalised-vertex set (the classic negative-edge bug).

    Counts edge-relaxation attempts so its work is comparable with the Bellman-Ford family. Terminates
    on every input (each vertex is finalised at most once); a safety cap guards pathological pushes.
    """
    timer = PhaseTimer()
    dist, pred = init_state(graph.n, source)
    out_start, out_edges = graph.out_adjacency()
    head, weight = graph.head, graph.weight
    finalised = np.zeros(graph.n, dtype=bool)
    attempts = 0
    relaxations = 0
    cap = max(graph.n * graph.n, graph.m * 4) + 16  # guard against degenerate pushing

    with timer.phase("convergence"):
        heap: list[tuple[float, int]] = [(0.0, source)]
        while heap and attempts <= cap:
            d, u = heapq.heappop(heap)
            if finalised[u]:
                continue
            finalised[u] = True  # the bug: u is now treated as final and never reconsidered
            for ei in range(out_start[u], out_start[u + 1]):
                e = int(out_edges[ei])
                v = int(head[e])
                w = float(weight[e])
                attempts += 1
                if not finalised[v] and d + w < dist[v]:
                    dist[v] = d + w
                    pred[v] = u
                    relaxations += 1
                    heapq.heappush(heap, (float(dist[v]), v))

    res = RunResult(
        algorithm="naive_dijkstra", source=source, dist=dist, pred=pred,
        attempts=int(attempts), relaxations=int(relaxations), passes=1, negative_cycle=False,
    )
    res.phase_times = timer.times
    return res
