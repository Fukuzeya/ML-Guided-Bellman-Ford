"""Safe ML-Guided Bellman-Ford — the proposed method (paper Algorithm 1).

Three phases with strictly separated responsibilities:

1. **Guided phase** (heuristic, *g* passes): once per pass, the policy scores the whole edge set in a
   single batched call; edges are relaxed in descending score order. Makes no correctness claim.
2. **Exact convergence**: deterministic full passes until a pass changes nothing, or the |V|-1 bound.
   Owns exact distances when no reachable negative cycle exists.
3. **Verification**: one more full pass; any further relaxation certifies a reachable negative cycle,
   so shortest paths are reported undefined (a cost-model inconsistency to be re-planned).

The policy touches only the order argument of an :func:`ordered_pass`; the convergence and verification
phases never consult it. Therefore *any* policy — well-trained, random, or adversarial — yields exactly
standard Bellman-Ford's distances and cycle verdict. Only the running time can change. The convergence
cap of |V|-1 is provably sufficient because guided relaxations only ever assign valid walk lengths, so
the post-guidance state is a valid distance over-estimate from which |V|-1 full passes always converge.
"""

from __future__ import annotations

import numpy as np

from app.core import _kernels as K
from app.core.bellman_ford import init_state, verify_negative_cycle
from app.core.metrics import PhaseTimer, RunResult
from app.core.policy import Policy
from app.graph.graph import Graph


def _descending_order(scores: np.ndarray) -> np.ndarray:
    """Edge-index permutation sorting ``scores`` high→low (stable, so ties keep input order)."""
    return np.argsort(-scores, kind="stable").astype(np.int32)


def ml_guided_bellman_ford(
    graph: Graph,
    source: int,
    policy: Policy,
    g: int = 3,
    feature_provider=None,
    collect_labels: bool = False,
) -> RunResult:
    """Run the proposed method from ``source`` using ``policy`` for ``g`` guided passes.

    Args:
        graph: the (possibly state-expanded) airspace graph.
        source: source vertex.
        policy: any :class:`~app.core.policy.Policy`; scored once per guided pass.
        g: guided-pass budget.
        feature_provider: optional object with ``prepare()`` (one-time static features, timed as the
            ``static`` phase) and ``features(pass_index, frac_changed_prev, n_success_prev, dist) ->
            ndarray`` (per-pass matrix; assembly + scoring timed as ``inference``). If ``None``, an
            empty matrix is passed and the policy must not require features (static/oracle/adversarial).
        collect_labels: if True, record per-edge on-policy productivity labels for the guided passes
            into ``result.extra['labels']`` (used by the ML training pipeline).

    Returns:
        :class:`RunResult` with the full phase-time decomposition and work counters.
    """
    timer = PhaseTimer()
    dist, pred = init_state(graph.n, source)
    m = graph.m

    # Phase 0: one-time static feature precomputation (charged honestly to T_static).
    if feature_provider is not None:
        with timer.phase("static"):
            feature_provider.prepare()

    attempts = relaxations = passes = 0
    guidance_attempts = 0
    frac_changed_prev = 0.0
    n_success_prev = 0
    labels_accum: list[np.ndarray] = []

    # Phase 1: guided passes — batched inference per pass, then ordered relaxation.
    for t in range(g):
        with timer.phase("inference"):
            if feature_provider is not None:
                feats = feature_provider.features(t, frac_changed_prev, n_success_prev, dist)
            else:
                feats = np.empty((m, 0), dtype=np.float64)
            scores = np.asarray(policy.score(feats), dtype=np.float64)
            order = _descending_order(scores)
        with timer.phase("guided"):
            if collect_labels:
                labels = np.zeros(m, dtype=np.int8)
                a, r = K.labelled_ordered_pass(
                    graph.tail, graph.head, graph.weight, dist, pred, order, labels
                )
                labels_accum.append(labels.copy())
            else:
                a, r = K.ordered_pass(graph.tail, graph.head, graph.weight, dist, pred, order)
        attempts += a
        relaxations += r
        guidance_attempts += a
        passes += 1
        # O(1) dynamic-feature counters for the next pass.
        frac_changed_prev = (r / m) if m else 0.0
        n_success_prev = r

    # Phase 2: exact convergence — deterministic full passes (no policy involvement).
    with timer.phase("convergence"):
        for _ in range(max(graph.n - 1, 0)):
            a, r = K.full_pass(graph.tail, graph.head, graph.weight, dist, pred)
            passes += 1
            attempts += a
            relaxations += r
            if r == 0:
                break

    # Phase 3: verification — the sole arbiter of negative-cycle existence.
    with timer.phase("verification"):
        neg = verify_negative_cycle(graph, dist, pred)
        attempts += m

    res = RunResult(
        algorithm=f"mlbf_{getattr(policy, 'name', 'policy')}", source=source, dist=dist, pred=pred,
        attempts=attempts, relaxations=relaxations, passes=passes, negative_cycle=neg,
        guidance_attempts=guidance_attempts,
    )
    res.phase_times = timer.times
    if collect_labels and labels_accum:
        res.extra["labels"] = labels_accum
    return res
