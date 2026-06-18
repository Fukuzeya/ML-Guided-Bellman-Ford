"""Queue-based label-correcting shortest paths (SPFA-style).

The principal cheap, deterministic competitor: it relaxes only the out-edges of recently improved
vertices, so on sparse graphs it avoids most of standard BF's wasted scans for free. A vertex
enqueued more than |V| times certifies a reachable negative cycle. It uses the same relaxation
primitive as every other algorithm, so its distances match BF exactly on cycle-free graphs.
"""

from __future__ import annotations

from app.core import _kernels as K
from app.core.bellman_ford import init_state
from app.core.metrics import PhaseTimer, RunResult
from app.graph.graph import Graph


def spfa(graph: Graph, source: int) -> RunResult:
    """Run SPFA from ``source``. Reports a reachable negative cycle via ``negative_cycle``."""
    timer = PhaseTimer()
    dist, pred = init_state(graph.n, source)
    out_start, out_edges = graph.out_adjacency()
    with timer.phase("convergence"):
        attempts, relaxations, neg = K.spfa_kernel(
            graph.tail, graph.head, graph.weight, out_start, out_edges, dist, pred, source, graph.n
        )
    res = RunResult(
        algorithm="spfa", source=source, dist=dist, pred=pred,
        attempts=int(attempts), relaxations=int(relaxations), passes=0,
        negative_cycle=bool(neg),
    )
    res.phase_times = timer.times
    return res
