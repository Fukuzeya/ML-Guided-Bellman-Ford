"""A single dispatch point for every deployable algorithm.

Tests, the experiment runner, and (later) the API all resolve algorithms by name through here, so the
exact same code paths are compared everywhere. The ML-guided method and the oracle are listed
separately because they need a policy / offline pass respectively.
"""

from __future__ import annotations

from collections.abc import Callable

from app.core.bellman_ford import early_stopping_bf, standard_bf, static_order_bf
from app.core.johnson_dijkstra import johnson_dijkstra
from app.core.metrics import RunResult
from app.core.oracle import oracle
from app.core.spfa import spfa
from app.graph.graph import Graph

# Deployable baselines (no training, no offline knowledge). Keys are stable identifiers used in CSVs.
BASELINES: dict[str, Callable[[Graph, int], RunResult]] = {
    "standard_bf": standard_bf,
    "early_stopping_bf": early_stopping_bf,
    "static_weight_asc": lambda g, s: static_order_bf(g, s, "weight_asc"),
    "static_negative_first": lambda g, s: static_order_bf(g, s, "negative_first"),
    "static_descent_first": lambda g, s: static_order_bf(g, s, "descent_first"),
    "spfa": spfa,
    "johnson_dijkstra": johnson_dijkstra,
}

# Reference algorithms that are not "deployable" but bound the comparison.
REFERENCE: dict[str, Callable[[Graph, int], RunResult]] = {
    "oracle": oracle,
}

# The classical baselines surfaced in the interactive dashboard. The dashboard compares the proposed
# guided method against just the two classical EXACT baselines (Standard Bellman-Ford and
# Johnson + Dijkstra) for clarity. The full BASELINES set (early-stopping, static orders, SPFA) is kept
# for the headless experiment runner and the correctness tests, but is not shown in the UI.
UI_BASELINES: list[str] = ["standard_bf", "johnson_dijkstra"]


def run_baseline(name: str, graph: Graph, source: int) -> RunResult:
    """Run a baseline by name."""
    if name in BASELINES:
        return BASELINES[name](graph, source)
    if name in REFERENCE:
        return REFERENCE[name](graph, source)
    raise KeyError(f"unknown algorithm: {name}")


def run_all_baselines(graph: Graph, source: int) -> dict[str, RunResult]:
    """Run every baseline from ``source`` and return name -> result."""
    return {name: fn(graph, source) for name, fn in BASELINES.items()}
