"""Controlled synthetic airspace-graph generators.

Two construction modes serve different experiments:

* **Potential mode** (``potential_graph``) builds weights from a feasible node potential,
  ``w(u,v) = base(u,v) + phi[u] - phi[v]`` with ``base >= 0``. Along *any* closed loop the potential
  terms telescope to zero, so the loop cost equals the sum of non-negative bases and **no negative
  cycle can exist**, while individual edges are freely negative. This gives the well-defined
  shortest-path task the scalability and no-cycle experiments require (paper §4.2).

* **Cycle injection** deliberately adds a known negative loop (reachable or unreachable from the
  canonical source 0) for the safety experiments, where detection — not speed — is the point.

All randomness flows from a single seed for reproducibility; the *actual* negative-edge fraction and
cycle structure are returned alongside the graph so experiments record what was really generated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.graph.graph import Graph
from app.seeds import rng


@dataclass(frozen=True)
class GenSpec:
    """Parameters of a synthetic graph (also forms its deterministic scenario ID)."""

    n: int
    density: float = 0.05
    neg_fraction: float = 0.25
    seed: int = 0
    cycle: str = "off"  # "off" | "reachable" | "unreachable"
    altitude_variation: float = 1.0
    wind_anomaly: float = 0.0
    kind: str = "synthetic-potential"


def _sample_edges(n: int, m: int, gen: np.random.Generator, limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``m`` distinct directed edges (no self-loops) as ``(tail, head)`` int32 arrays.

    ``limit`` restricts endpoints to vertices ``[0, limit)`` (used to keep an injected unreachable
    cycle in a region the rest of the graph never points into).
    """
    pool = limit if limit is not None else n
    max_edges = pool * (pool - 1)
    m = min(m, max_edges)
    # Encode (u,v) as u*n+v, reject self-loops, draw distinct codes.
    chosen: set[int] = set()
    tails = np.empty(m, dtype=np.int32)
    heads = np.empty(m, dtype=np.int32)
    count = 0
    # Over-sample in batches to fill m distinct edges efficiently on sparse graphs.
    while count < m:
        need = m - count
        u = gen.integers(0, pool, size=need * 2)
        v = gen.integers(0, pool, size=need * 2)
        for a, b in zip(u, v, strict=False):
            if a == b:
                continue
            code = int(a) * n + int(b)
            if code in chosen:
                continue
            chosen.add(code)
            tails[count] = a
            heads[count] = b
            count += 1
            if count == m:
                break
    return tails, heads


def potential_graph(spec: GenSpec) -> tuple[Graph, dict]:
    """Build a graph with negative edges but provably no negative cycle, per ``spec``.

    Returns ``(graph, info)`` where ``info`` records the realised negative fraction and any injected
    cycle. The neg-fraction target is met approximately by scaling the base-cost spread against the
    potential spread.
    """
    gen = rng(spec.seed)
    n = spec.n
    m = max(int(round(spec.density * n * (n - 1))), n)  # at least ~one out-edge per node on average

    # For an unreachable cycle, reserve the top-k vertices and sample no base edges touching them, so
    # nothing in the main graph can reach the injected loop.
    k = min(4, max(3, n // 10))
    limit = (n - k) if spec.cycle == "unreachable" else None
    tail, head = _sample_edges(n, m, gen, limit=limit)

    # Node potentials drive negativity; non-negative bases keep every closed loop non-negative.
    # weight = base + phi[tail] - phi[head] = base - diff, with diff = phi[head] - phi[tail].
    phi = gen.normal(0.0, 1.0, size=n) * (5.0 * spec.altitude_variation)
    diff = phi[head] - phi[tail]
    # An edge is negative iff base < diff. With base ~ c + |noise|, choosing c at the (1 - target)
    # quantile of diff makes about a `target` share of edges negative. c is floored at 0 so bases
    # stay non-negative (the no-negative-cycle guarantee); high targets are met only approximately,
    # and the realised fraction is reported in `info`.
    target = float(np.clip(spec.neg_fraction, 0.0, 0.95))
    c = float(np.quantile(diff, 1.0 - target)) if target > 0 else float(diff.max() + 1.0)
    base = np.abs(gen.normal(0.0, 0.5, size=m)) + max(c, 0.0)
    weight = base + phi[tail] - phi[head]

    info: dict = {"injected_cycle": None}
    if spec.cycle in ("reachable", "unreachable"):
        tail, head, weight, info["injected_cycle"] = _inject_cycle(
            n, k, tail, head, weight, spec.cycle
        )

    g = Graph(n=n, tail=tail.astype(np.int32), head=head.astype(np.int32), weight=weight.astype(np.float64))
    info["neg_fraction_actual"] = g.negative_fraction
    info["m"] = g.m
    info["spec"] = spec
    return g, info


def _inject_cycle(
    n: int,
    k: int,
    tail: np.ndarray,
    head: np.ndarray,
    weight: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Add a known negative-cost directed loop. ``reachable`` connects it from source 0.

    For ``unreachable`` the loop sits on the reserved top-k vertices (``[n-k, n)``) which the base
    graph never points into, so source 0 genuinely cannot reach it.
    """
    if mode == "reachable":
        nodes = list(range(1, 1 + k))  # near the source so 0 can reach them
        connector = [(0, nodes[0], 1.0)]
    else:
        nodes = list(range(n - k, n))  # reserved, isolated region
        connector = []
    loop_edges = []
    for a, b in zip(nodes, nodes[1:] + nodes[:1], strict=False):
        loop_edges.append((a, b, -2.0))  # k * (-2) is strongly negative
    new = connector + loop_edges
    nt = np.concatenate([tail, np.array([e[0] for e in new], dtype=np.int32)])
    nh = np.concatenate([head, np.array([e[1] for e in new], dtype=np.int32)])
    nw = np.concatenate([weight, np.array([e[2] for e in new], dtype=np.float64)])
    return nt, nh, nw, nodes


def make_graph(spec: GenSpec) -> Graph:
    """Convenience wrapper returning just the graph."""
    g, _ = potential_graph(spec)
    return g
