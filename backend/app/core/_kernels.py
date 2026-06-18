"""Numba JIT relaxation kernels — the single shared relaxation core.

Every algorithm in the project (standard / early-stopping / static-order BF, SPFA, the guided phase
of the proposed method, the oracle) reaches a distance value only by calling :func:`_relax` here.
That is correctness-invariant #4 made physical: benchmarks compare *scheduling*, never two different
relaxation implementations.

Numba is mandatory, not an optimisation: a relaxation is ~2 adds + 1 compare, so pure-Python passes
over tens of thousands of edges for up to |V|-1 iterations are prohibitively slow (~minutes/run).
JIT compilation brings the inner loop to native speed while the per-*pass* orchestration stays in
Python so metrics and snapshots can be captured between passes.

All kernels take ``int32`` endpoint arrays and ``float64`` ``dist``/``weight`` arrays and an
``int32`` ``pred`` array (``-1`` = no predecessor). Unreached vertices carry ``+inf``.
"""

from __future__ import annotations

import numpy as np
from numba import njit

INF = np.inf


@njit(cache=True, inline="always")
def _relax(dist, pred, u, v, w):
    """THE relaxation primitive: lower ``dist[v]`` via edge ``(u, v, w)`` if doing so improves it.

    Returns 1 if the relaxation improved a distance, else 0. This is the only place a distance is
    ever written, so no policy or scheduler can alter the value it computes — only the order in
    which it is called.
    """
    du = dist[u]
    if du != INF:
        nd = du + w
        if nd < dist[v]:
            dist[v] = nd
            pred[v] = u
            return 1
    return 0


@njit(cache=True)
def full_pass(tail, head, weight, dist, pred):
    """One Bellman-Ford pass over every edge in array order.

    Returns ``(attempts, relaxations)``: attempts is exactly the edge count (the platform-independent
    work unit), relaxations is how many improved a distance.
    """
    relaxations = 0
    m = tail.shape[0]
    for e in range(m):
        relaxations += _relax(dist, pred, tail[e], head[e], weight[e])
    return m, relaxations


@njit(cache=True)
def ordered_pass(tail, head, weight, dist, pred, order):
    """One pass that relaxes edges in the sequence given by ``order`` (an edge-index permutation).

    This is the kernel the guided phase uses: the ML policy supplies ``order`` (descending score),
    and the same :func:`_relax` primitive runs. Returns ``(attempts, relaxations)``.
    """
    relaxations = 0
    k = order.shape[0]
    for i in range(k):
        e = order[i]
        relaxations += _relax(dist, pred, tail[e], head[e], weight[e])
    return k, relaxations


@njit(cache=True)
def labelled_full_pass(tail, head, weight, dist, pred, labels):
    """A full pass that also records, per edge, whether that relaxation *was productive* (1/0).

    Used for on-policy label generation: ``labels`` is written in-place, indexed by edge, capturing
    the productivity signal against the distance state this very schedule induces.
    """
    relaxations = 0
    m = tail.shape[0]
    for e in range(m):
        r = _relax(dist, pred, tail[e], head[e], weight[e])
        labels[e] = r
        relaxations += r
    return m, relaxations


@njit(cache=True)
def labelled_ordered_pass(tail, head, weight, dist, pred, order, labels):
    """As :func:`ordered_pass`, but records productivity per edge into ``labels`` (indexed by edge)."""
    relaxations = 0
    k = order.shape[0]
    for i in range(k):
        e = order[i]
        r = _relax(dist, pred, tail[e], head[e], weight[e])
        labels[e] = r
        relaxations += r
    return k, relaxations


@njit(cache=True)
def spfa_kernel(tail, head, weight, out_start, out_edges, dist, pred, source, n):
    """Queue-based label-correcting relaxation (SPFA-style) with negative-cycle detection.

    Relaxes only the out-edges of recently improved vertices. A vertex enqueued more than ``n`` times
    certifies a reachable negative cycle (returned via ``neg_cycle`` = 1). Uses the same
    :func:`_relax` primitive so its results are identical to BF on cycle-free graphs.

    Returns ``(attempts, relaxations, neg_cycle)``.
    """
    in_queue = np.zeros(n, dtype=np.uint8)
    enq_count = np.zeros(n, dtype=np.int64)
    # Simple ring/grow queue via a Python-list-like dynamic array is awkward in nopython mode;
    # use a plain list of ints, which Numba supports as a typed list of int64.
    queue = [source]
    in_queue[source] = 1
    enq_count[source] = 1
    attempts = 0
    relaxations = 0
    neg_cycle = 0
    qi = 0
    while qi < len(queue):
        u = queue[qi]
        qi += 1
        in_queue[u] = 0
        if dist[u] == INF:
            continue
        start = out_start[u]
        end = out_start[u + 1]
        for idx in range(start, end):
            e = out_edges[idx]
            v = head[e]
            attempts += 1
            r = _relax(dist, pred, u, v, weight[e])
            if r == 1:
                relaxations += 1
                if in_queue[v] == 0:
                    queue.append(v)
                    in_queue[v] = 1
                    enq_count[v] += 1
                    if enq_count[v] > n:
                        neg_cycle = 1
                        return attempts, relaxations, neg_cycle
    return attempts, relaxations, neg_cycle


@njit(cache=True)
def pass_track_last(tail, head, weight, dist, pred):
    """A full pass that also returns the last vertex whose distance improved (-1 if none).

    Used by negative-cycle reconstruction: after |V| passes, a vertex still improving lies on (or is
    reachable into) a negative cycle, and walking ``pred`` back from it recovers the loop.
    """
    relaxations = 0
    last = -1
    m = tail.shape[0]
    for e in range(m):
        v = head[e]
        r = _relax(dist, pred, tail[e], v, weight[e])
        if r == 1:
            relaxations += 1
            last = v
    return relaxations, last


@njit(cache=True)
def dijkstra_kernel(tail, head, weight, out_start, out_edges, dist, pred, source, n):
    """Dijkstra over non-negative reduced weights (used by the Johnson baseline).

    Binary-heap-free simple implementation with an O(n^2)-ish selection is avoided; instead a basic
    array-scan heap stand-in keeps it dependency-free and Numba-friendly. Returns ``attempts``
    (settle operations) for fair work accounting. Assumes all ``weight`` >= 0.
    """
    visited = np.zeros(n, dtype=np.uint8)
    attempts = 0
    for _ in range(n):
        # Select the unvisited vertex of minimum tentative distance.
        u = -1
        best = INF
        for w in range(n):
            if visited[w] == 0 and dist[w] < best:
                best = dist[w]
                u = w
        if u == -1:
            break
        visited[u] = 1
        start = out_start[u]
        end = out_start[u + 1]
        for idx in range(start, end):
            e = out_edges[idx]
            v = head[e]
            attempts += 1
            _relax(dist, pred, u, v, weight[e])
    return attempts
