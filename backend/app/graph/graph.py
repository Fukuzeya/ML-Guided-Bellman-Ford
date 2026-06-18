"""The shared directed-weighted-graph container.

Every algorithm in the project consumes a :class:`Graph`. It stores edges as three parallel NumPy
arrays (``tail``, ``head``, ``weight``) — the exact layout the Bellman-Ford kernels scan — plus a
CSR-style out-adjacency for the queue-based (SPFA) variant. Optional ``cost_terms`` retains the
per-edge energy-term breakdown so the cycle-forensics view can say *which* term drove a loop negative.

Arrays are typed (``int32`` indices, ``float64`` weights) so they pass straight into Numba kernels
with no per-call conversion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Canonical energy-term order; columns of ``cost_terms`` follow this. Penalties are non-negative,
# credits are stored as the (non-negative) magnitude that is subtracted.
COST_TERMS: tuple[str, ...] = (
    "base_flight",
    "climb",
    "headwind",
    "risk",
    "restricted_zone",
    "tailwind_assist",  # subtracted
    "descent_glide",  # subtracted
    "windshear_harvest",  # subtracted
)
CREDIT_TERMS: frozenset[str] = frozenset({"tailwind_assist", "descent_glide", "windshear_harvest"})


@dataclass(frozen=True)
class Graph:
    """A directed, weighted graph in edge-list form.

    Attributes:
        n: number of vertices (vertices are ``0..n-1``).
        tail: ``int32[m]`` source vertex of each edge.
        head: ``int32[m]`` target vertex of each edge.
        weight: ``float64[m]`` edge weight (may be negative).
        cost_terms: optional ``float64[m, 8]`` energy-term breakdown (see :data:`COST_TERMS`).
        node_meta: optional per-node attributes (e.g. lat/lon/alt for airspace graphs).
    """

    n: int
    tail: np.ndarray
    head: np.ndarray
    weight: np.ndarray
    cost_terms: np.ndarray | None = None
    node_meta: dict[str, np.ndarray] | None = None

    def __post_init__(self) -> None:
        if not (self.tail.shape == self.head.shape == self.weight.shape):
            raise ValueError("tail, head, weight must have identical shape")
        if self.tail.ndim != 1:
            raise ValueError("edge arrays must be 1-D")
        if self.m and (int(self.tail.max(initial=0)) >= self.n or int(self.head.max(initial=0)) >= self.n):
            raise ValueError("edge endpoint exceeds vertex count")

    @property
    def m(self) -> int:
        """Number of edges."""
        return int(self.tail.shape[0])

    @property
    def density(self) -> float:
        """Edge density ``m / (n*(n-1))`` for a simple directed graph (0 when n<2)."""
        return self.m / (self.n * (self.n - 1)) if self.n > 1 else 0.0

    @property
    def negative_fraction(self) -> float:
        """Fraction of edges with strictly negative weight."""
        return float((self.weight < 0).mean()) if self.m else 0.0

    @classmethod
    def from_edges(
        cls,
        n: int,
        edges: list[tuple[int, int, float]],
        cost_terms: np.ndarray | None = None,
        node_meta: dict[str, np.ndarray] | None = None,
    ) -> Graph:
        """Build from a list of ``(u, v, w)`` triples (convenience for tests and fixtures)."""
        if edges:
            arr = np.asarray(edges, dtype=np.float64)
            tail = arr[:, 0].astype(np.int32)
            head = arr[:, 1].astype(np.int32)
            weight = arr[:, 2].astype(np.float64)
        else:
            tail = np.empty(0, dtype=np.int32)
            head = np.empty(0, dtype=np.int32)
            weight = np.empty(0, dtype=np.float64)
        return cls(n=n, tail=tail, head=head, weight=weight, cost_terms=cost_terms, node_meta=node_meta)

    def out_adjacency(self) -> tuple[np.ndarray, np.ndarray]:
        """CSR out-adjacency for the SPFA queue loop.

        Returns ``(out_start, out_edges)`` where the outgoing edge indices of vertex ``u`` are
        ``out_edges[out_start[u]:out_start[u+1]]``. Built lazily; cheap relative to a full run.
        """
        out_start = np.zeros(self.n + 1, dtype=np.int32)
        # Count out-degrees, then prefix-sum into start offsets.
        np.add.at(out_start, self.tail.astype(np.int64) + 1, 1)
        np.cumsum(out_start, out=out_start)
        out_edges = np.empty(self.m, dtype=np.int32)
        cursor = out_start[:-1].copy()
        for e in range(self.m):
            u = self.tail[e]
            out_edges[cursor[u]] = e
            cursor[u] += 1
        return out_start, out_edges
