"""Bellman-Ford family: standard, early-stopping, and static-order variants.

All three relax through the shared kernel (:mod:`app.core._kernels`) and share one convergence helper,
so they differ only in *scheduling* — which is exactly the variable the study isolates. Each ends with
the standard single verification pass: any edge still relaxable after the convergence bound certifies a
reachable negative cycle, at which point shortest paths are undefined.
"""

from __future__ import annotations

import numpy as np

from app.core import _kernels as K
from app.core.metrics import PhaseTimer, RunResult
from app.graph.graph import Graph


def init_state(n: int, source: int) -> tuple[np.ndarray, np.ndarray]:
    """Fresh ``(dist, pred)`` with ``dist[source]=0``, everything else ``+inf`` / ``-1``."""
    dist = np.full(n, np.inf, dtype=np.float64)
    pred = np.full(n, -1, dtype=np.int32)
    dist[source] = 0.0
    return dist, pred


def verify_negative_cycle(graph: Graph, dist: np.ndarray, pred: np.ndarray) -> bool:
    """One extra full pass; a relaxation here certifies a reachable negative cycle."""
    _, relaxations = K.full_pass(graph.tail, graph.head, graph.weight, dist, pred)
    return relaxations > 0


def _converge_full(
    graph: Graph,
    dist: np.ndarray,
    pred: np.ndarray,
    max_passes: int,
    early_stop: bool,
) -> tuple[int, int, int]:
    """Run full passes up to ``max_passes``. Returns ``(passes_done, attempts, relaxations)``.

    With ``early_stop`` the loop halts the moment a pass changes nothing (the convergence point k);
    without it the loop always runs ``max_passes`` passes (textbook Standard BF behaviour).
    """
    attempts = relaxations = passes = 0
    for _ in range(max_passes):
        a, r = K.full_pass(graph.tail, graph.head, graph.weight, dist, pred)
        passes += 1
        attempts += a
        relaxations += r
        if early_stop and r == 0:
            break
    return passes, attempts, relaxations


def standard_bf(graph: Graph, source: int) -> RunResult:
    """Textbook Bellman-Ford: exactly |V|-1 full passes, then verification.

    This is the correctness reference and the worst-case-work baseline (it never stops early), so it
    is where the proposed method's pass-count advantage shows most starkly.
    """
    timer = PhaseTimer()
    dist, pred = init_state(graph.n, source)
    with timer.phase("convergence"):
        passes, attempts, relaxations = _converge_full(
            graph, dist, pred, max_passes=max(graph.n - 1, 0), early_stop=False
        )
    with timer.phase("verification"):
        neg = verify_negative_cycle(graph, dist, pred)
    res = RunResult(
        algorithm="standard_bf", source=source, dist=dist, pred=pred,
        attempts=attempts, relaxations=relaxations, passes=passes, negative_cycle=neg,
    )
    res.phase_times = timer.times
    return res


def early_stopping_bf(graph: Graph, source: int) -> RunResult:
    """Bellman-Ford that halts when a pass makes no change — a fair practical baseline."""
    timer = PhaseTimer()
    dist, pred = init_state(graph.n, source)
    with timer.phase("convergence"):
        passes, attempts, relaxations = _converge_full(
            graph, dist, pred, max_passes=max(graph.n - 1, 0), early_stop=True
        )
    with timer.phase("verification"):
        neg = verify_negative_cycle(graph, dist, pred)
    res = RunResult(
        algorithm="early_stopping_bf", source=source, dist=dist, pred=pred,
        attempts=attempts, relaxations=relaxations, passes=passes, negative_cycle=neg,
    )
    res.phase_times = timer.times
    return res


def static_order(graph: Graph, key: str) -> np.ndarray:
    """Edge-index permutation for a fixed hand-crafted order.

    ``weight_asc`` relaxes cheapest edges first; ``negative_first`` relaxes negative-weight edges
    first; ``descent_first`` relaxes the largest descents (most negative altitude change) first.
    """
    if key == "weight_asc":
        return np.argsort(graph.weight, kind="stable").astype(np.int32)
    if key == "negative_first":
        return np.argsort(graph.weight < 0, kind="stable")[::-1].astype(np.int32)
    if key == "descent_first":
        if graph.cost_terms is None:
            return np.argsort(graph.weight, kind="stable").astype(np.int32)
        # descent_glide is column 6; larger credit = steeper descent = earlier.
        return np.argsort(graph.cost_terms[:, 6], kind="stable")[::-1].astype(np.int32)
    raise ValueError(f"unknown static order: {key}")


def static_order_bf(graph: Graph, source: int, key: str = "weight_asc") -> RunResult:
    """Bellman-Ford that relaxes edges in a fixed order each pass until convergence, then verifies.

    Tests whether a trivial deterministic rule already captures the ordering benefit a learned policy
    seeks — an honest, near-free competitor.
    """
    timer = PhaseTimer()
    dist, pred = init_state(graph.n, source)
    order = static_order(graph, key)
    attempts = relaxations = passes = 0
    with timer.phase("convergence"):
        for _ in range(max(graph.n - 1, 0)):
            a, r = K.ordered_pass(graph.tail, graph.head, graph.weight, dist, pred, order)
            passes += 1
            attempts += a
            relaxations += r
            if r == 0:
                break
    with timer.phase("verification"):
        neg = verify_negative_cycle(graph, dist, pred)
    res = RunResult(
        algorithm=f"static_{key}", source=source, dist=dist, pred=pred,
        attempts=attempts, relaxations=relaxations, passes=passes, negative_cycle=neg,
    )
    res.phase_times = timer.times
    return res
