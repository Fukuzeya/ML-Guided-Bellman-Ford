"""Invariant 3: the verification pass alone decides cycle existence, and every algorithm agrees.

Reachable negative cycles must be reported by Bellman-Ford, SPFA, the ML-guided method (under any
policy), and the negative-cycle reconstructor; an unreachable cycle must NOT be reported from a source
that cannot reach it.
"""

from __future__ import annotations

from app.core.bellman_ford import standard_bf
from app.core.ml_guided_bellman_ford import ml_guided_bellman_ford
from app.core.negcycle import defined_solution, find_negative_cycle
from app.core.policy import AdversarialPolicy
from app.core.spfa import spfa


def test_reachable_cycle_detected_by_all(cycle_graph):
    graph, mode = cycle_graph
    bf = standard_bf(graph, 0)
    sp = spfa(graph, 0)
    ml = ml_guided_bellman_ford(graph, 0, AdversarialPolicy(graph.m, seed=1, mode="reverse"), g=3)

    if mode == "reachable":
        assert bf.negative_cycle, "standard BF missed a reachable negative cycle"
        assert sp.negative_cycle, "SPFA missed a reachable negative cycle"
        assert ml.negative_cycle, "ML-guided missed a reachable negative cycle (policy must not hide it)"
        assert not defined_solution(graph, 0)
    else:
        # The cycle is unreachable from source 0, so source 0 has a defined solution.
        assert not bf.negative_cycle
        assert not ml.negative_cycle
        assert defined_solution(graph, 0)


def test_cycle_reconstruction_is_negative(cycle_graph):
    graph, mode = cycle_graph
    if mode != "reachable":
        return
    report = find_negative_cycle(graph, source=0)
    assert report is not None
    assert report.total_cost < 0, "reconstructed loop must have negative total cost"
    assert report.reachable_from_source
    assert len(report.vertices) >= 2


def test_unreachable_cycle_found_globally_but_not_from_source(cycle_graph):
    graph, mode = cycle_graph
    if mode != "unreachable":
        return
    # Global search (source=None) should still find the injected loop somewhere in the graph...
    assert find_negative_cycle(graph, source=None) is not None
    # ...but it is not reachable from source 0.
    assert defined_solution(graph, 0)
