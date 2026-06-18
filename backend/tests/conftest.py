"""Shared fixtures: deterministic synthetic graphs across the regimes the invariants must hold in."""

from __future__ import annotations

import numpy as np
import pytest

from app.graph.graph import Graph
from app.graph.synthetic import GenSpec, make_graph, potential_graph


@pytest.fixture
def tiny_graph() -> Graph:
    """A hand-checked 5-node graph with a negative edge and no negative cycle."""
    edges = [(0, 1, 4.0), (0, 2, 5.0), (1, 2, -3.0), (2, 3, 2.0), (1, 3, 6.0), (3, 4, 1.0)]
    return Graph.from_edges(5, edges)


@pytest.fixture(params=[0, 1, 2, 3])
def nocycle_graph(request) -> Graph:
    """Several no-negative-cycle synthetic graphs (varied seed, size, density, neg fraction)."""
    specs = [
        GenSpec(n=40, density=0.08, neg_fraction=0.2, seed=request.param),
        GenSpec(n=80, density=0.05, neg_fraction=0.35, seed=request.param + 10),
        GenSpec(n=120, density=0.03, neg_fraction=0.1, seed=request.param + 20),
        GenSpec(n=60, density=0.12, neg_fraction=0.4, seed=request.param + 30),
    ]
    return make_graph(specs[request.param])


@pytest.fixture(params=["reachable", "unreachable"])
def cycle_graph(request) -> tuple[Graph, str]:
    """A synthetic graph with a deliberately injected negative cycle (reachable / unreachable from 0)."""
    spec = GenSpec(n=50, density=0.06, neg_fraction=0.3, seed=7, cycle=request.param)
    g, info = potential_graph(spec)
    return g, request.param
