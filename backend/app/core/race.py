"""Per-pass snapshot capture for the algorithm-race / propagation animation.

The dashboard must animate *real* algorithm state, never a re-simulation (mega-prompt §6). This module
re-runs each algorithm **pass by pass at the Python level, calling the exact same Numba kernels**,
snapshotting after every pass. Because the kernels are the shared relaxation core, the captured frames
are the genuine distance evolution — just observed between passes.

Each frame records the phase, pass index, cumulative work, the vertices whose distance improved that
pass (the visible "ripple" from the hub), and the fraction of reached vertices. Frame count and the
per-frame changed-vertex list are capped so payloads stay small for large graphs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from app.core import _kernels as K
from app.core.bellman_ford import init_state, static_order, verify_negative_cycle
from app.core.ml_guided_bellman_ford import _descending_order
from app.core.policy import Policy
from app.graph.graph import Graph

MAX_FRAMES = 200
MAX_CHANGED = 400

# Algorithms that expose a clean pass structure, so their propagation is directly comparable.
PASS_BASED = (
    "standard_bf",
    "early_stopping_bf",
    "static_weight_asc",
    "static_negative_first",
    "static_descent_first",
    "mlbf",
)
_STATIC_KEY = {
    "static_weight_asc": "weight_asc",
    "static_negative_first": "negative_first",
    "static_descent_first": "descent_first",
}


@dataclass
class Frame:
    """One pass-level snapshot of an algorithm's progress."""

    phase: str
    pass_index: int
    relaxed: int
    attempts: int
    frac_reached: float
    changed_nodes: list[int] = field(default_factory=list)


@dataclass
class RaceTrace:
    """A full sequence of frames plus the final outcome for one algorithm."""

    algorithm: str
    frames: list[Frame]
    negative_cycle: bool
    total_attempts: int
    passes: int
    dist: list[float]

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "frames": [asdict(f) for f in self.frames],
            "negative_cycle": self.negative_cycle,
            "total_attempts": self.total_attempts,
            "passes": self.passes,
            "dist": [None if not np.isfinite(d) else float(d) for d in self.dist],
        }


def _changed(prev: np.ndarray, cur: np.ndarray) -> list[int]:
    """Vertices whose distance strictly decreased between two snapshots (capped)."""
    idx = np.flatnonzero(cur < prev)
    if idx.size > MAX_CHANGED:
        idx = idx[:MAX_CHANGED]
    return [int(i) for i in idx]


def _reached(dist: np.ndarray) -> float:
    return float(np.isfinite(dist).mean())


def trace_algorithm(
    graph: Graph,
    source: int,
    algo: str,
    policy: Policy | None = None,
    g: int = 4,
    feature_provider=None,
    max_frames: int = MAX_FRAMES,
) -> RaceTrace:
    """Run ``algo`` from ``source`` pass by pass, capturing a frame per pass.

    Supported ``algo`` values are in :data:`PASS_BASED`. ``mlbf`` requires ``policy`` (and optionally a
    ``feature_provider``); the static orders and the BF variants need neither. All paths end with the
    standard verification pass so the reported negative-cycle verdict matches the real algorithms.
    """
    dist, pred = init_state(graph.n, source)
    frames: list[Frame] = []
    attempts = passes = 0
    prev = dist.copy()
    m = graph.m
    n = graph.n
    tail, head, weight = graph.tail, graph.head, graph.weight

    def snap(phase: str, idx: int, relaxed: int) -> None:
        if len(frames) < max_frames:
            frames.append(Frame(phase, idx, int(relaxed), attempts, _reached(dist), _changed(prev, dist)))

    if algo == "mlbf":
        if policy is None:
            raise ValueError("mlbf trace requires a policy")
        if feature_provider is not None:
            feature_provider.prepare()
        frac_prev = 0.0
        nsucc = 0
        for t in range(g):
            if feature_provider is not None:
                feats = feature_provider.features(t, frac_prev, nsucc, dist)
            else:
                feats = np.empty((m, 0), dtype=np.float64)
            order = _descending_order(np.asarray(policy.score(feats), dtype=np.float64))
            _, r = K.ordered_pass(tail, head, weight, dist, pred, order)
            attempts += m
            passes += 1
            snap("guided", t, r)
            prev = dist.copy()
            frac_prev = (r / m) if m else 0.0
            nsucc = int(r)
        conv_bound = max(n - 1, 0)
        for t in range(conv_bound):
            _, r = K.full_pass(tail, head, weight, dist, pred)
            attempts += m
            passes += 1
            snap("convergence", t, r)
            prev = dist.copy()
            if r == 0:
                break
            if t + 1 >= max_frames:  # stop simulating once the animation is full; account the rest
                remaining = conv_bound - t - 1
                attempts += m * remaining
                passes += remaining
                break
        name = f"mlbf_{getattr(policy, 'name', 'policy')}"

    elif algo in _STATIC_KEY:
        order = static_order(graph, _STATIC_KEY[algo])
        bound = max(n - 1, 0)
        for t in range(bound):
            _, r = K.ordered_pass(tail, head, weight, dist, pred, order)
            attempts += m
            passes += 1
            snap("guided", t, r)
            prev = dist.copy()
            if r == 0:
                break
            if t + 1 >= max_frames:
                remaining = bound - t - 1
                attempts += m * remaining
                passes += remaining
                break
        name = algo

    else:  # standard_bf / early_stopping_bf
        early = algo == "early_stopping_bf"
        bound = max(n - 1, 0)
        converged_at: int | None = None
        idle_shown = 0
        for t in range(bound):
            _, r = K.full_pass(tail, head, weight, dist, pred)
            attempts += m
            passes += 1
            snap("convergence", t, r)
            prev = dist.copy()
            if r == 0:
                if early:
                    break
                # Standard BF does not early-stop. Emit a few idle frames so the animation visibly
                # shows it still scanning every edge after early-stopping would have finished, then
                # account for the remaining identical passes and stop.
                if converged_at is None:
                    converged_at = t
                idle_shown += 1
                if idle_shown >= 8:
                    attempts += m * (bound - t - 1)
                    passes = bound
                    break
            elif t + 1 >= max_frames:
                # Not converged by the frame cap (e.g. a reachable negative cycle keeps changing
                # distances): stop simulating and account the remaining full-bound work honestly.
                remaining = bound - t - 1
                attempts += m * remaining
                passes += remaining
                break
        name = algo

    neg = verify_negative_cycle(graph, dist, pred)
    attempts += m
    return RaceTrace(name, frames, neg, attempts, passes, dist.tolist())


# Backwards-compatible helpers used by the /ws/race streamer.
def trace_standard_bf(graph: Graph, source: int, max_frames: int = MAX_FRAMES) -> RaceTrace:
    return trace_algorithm(graph, source, "standard_bf", max_frames=max_frames)


def trace_guided(
    graph: Graph, source: int, policy: Policy, g: int = 4, feature_provider=None,
    max_frames: int = MAX_FRAMES,
) -> RaceTrace:
    return trace_algorithm(graph, source, "mlbf", policy=policy, g=g,
                           feature_provider=feature_provider, max_frames=max_frames)
