"""Negative-cycle detection, reconstruction, and forensics.

In this application a reachable negative cycle is **not** a usable route — it is a cost-model
validation signal (paper §3.5): a static airspace graph cannot represent unbounded energy harvest, so a
net-negative loop means the discretised energy model is internally inconsistent for that instance, and
the route must be rejected and re-planned. These utilities certify such a cycle, recover the offending
loop, total its cost, and name the energy term that drove it negative — exactly what the cycle-forensics
view needs to explain *why* consistency broke.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.core import _kernels as K
from app.core.energy import dominant_negative_term
from app.graph.graph import Graph


@dataclass
class CycleReport:
    """A recovered reachable negative cycle."""

    vertices: list[int]  # cycle in order, first vertex repeated implicitly by the closing edge
    edges: list[int]  # edge indices traversed
    total_cost: float
    dominant_term: str | None  # which credit term contributed most of the negativity
    reachable_from_source: bool


def find_negative_cycle(graph: Graph, source: int | None = None) -> CycleReport | None:
    """Detect and reconstruct a negative cycle.

    With ``source`` set, only cycles reachable *from that source* are found (init from the source).
    With ``source=None`` all vertices start at 0, so any negative cycle in the graph is detectable.
    Returns ``None`` if no qualifying negative cycle exists.
    """
    n = graph.n
    if source is None:
        dist = np.zeros(n, dtype=np.float64)
    else:
        dist = np.full(n, np.inf, dtype=np.float64)
        dist[source] = 0.0
    pred = np.full(n, -1, dtype=np.int32)

    last = -1
    for _ in range(n):
        relaxations, x = K.pass_track_last(graph.tail, graph.head, graph.weight, dist, pred)
        last = x
        if relaxations == 0:
            return None  # converged => no negative cycle
    if last == -1:
        return None

    # Walk n steps back to guarantee we are inside the cycle, then collect it.
    v = last
    for _ in range(n):
        v = int(pred[v])
        if v == -1:
            return None
    cycle_vertices: list[int] = []
    cur = v
    while True:
        cycle_vertices.append(cur)
        cur = int(pred[cur])
        if cur == v or cur == -1:
            break
    cycle_vertices.reverse()

    # Map consecutive vertices back to edge indices and total the cost.
    edges = _edges_for_path(graph, cycle_vertices + [cycle_vertices[0]])
    total = float(graph.weight[edges].sum()) if edges else 0.0

    dom: str | None = None
    if graph.cost_terms is not None and edges:
        dom = dominant_negative_term(graph.cost_terms[edges].sum(axis=0))

    reachable = source is None or _is_reachable(graph, source, cycle_vertices[0])
    return CycleReport(
        vertices=cycle_vertices, edges=edges, total_cost=total,
        dominant_term=dom, reachable_from_source=reachable,
    )


def defined_solution(graph: Graph, source: int) -> bool:
    """True iff ``source`` has a defined shortest-path solution (no reachable negative cycle)."""
    return find_negative_cycle(graph, source=source) is None


def _edges_for_path(graph: Graph, path: list[int]) -> list[int]:
    """Resolve consecutive ``(u, v)`` pairs in ``path`` to a representative edge index each."""
    # Build a (u,v)->edge lookup once; pick the minimum-weight parallel edge (the one a cycle uses).
    lookup: dict[tuple[int, int], int] = {}
    for e in range(graph.m):
        key = (int(graph.tail[e]), int(graph.head[e]))
        if key not in lookup or graph.weight[e] < graph.weight[lookup[key]]:
            lookup[key] = e
    out: list[int] = []
    for u, v in zip(path[:-1], path[1:], strict=False):
        e = lookup.get((u, v))
        if e is None:
            return []
        out.append(e)
    return out


def _is_reachable(graph: Graph, source: int, target: int) -> bool:
    """Plain BFS reachability over the directed graph."""
    if source == target:
        return True
    out_start, out_edges = graph.out_adjacency()
    seen = np.zeros(graph.n, dtype=bool)
    stack = [source]
    seen[source] = True
    while stack:
        u = stack.pop()
        for idx in range(out_start[u], out_start[u + 1]):
            v = int(graph.head[out_edges[idx]])
            if v == target:
                return True
            if not seen[v]:
                seen[v] = True
                stack.append(v)
    return False
