"""Batched inference helpers for the guided method.

The proposed framework scores the whole edge set in one call per pass (never per edge), so deploying a
trained policy is just running :func:`ml_guided_bellman_ford` with a :class:`FeatureProvider` and a
:class:`ModelPolicy`. Per-pass inference time is *measured directly* here rather than estimated, so the
honest-overhead accounting uses real numbers.
"""

from __future__ import annotations

import time

import numpy as np

from app.core.metrics import RunResult
from app.core.ml_guided_bellman_ford import ml_guided_bellman_ford
from app.graph.graph import Graph
from app.ml.features import FeatureProvider
from app.ml.train import ModelPolicy


def guided_run(graph: Graph, source: int, policy: ModelPolicy, g: int = 4) -> RunResult:
    """Run the proposed method from ``source`` with a trained policy and a fresh feature provider."""
    provider = FeatureProvider(graph)
    return ml_guided_bellman_ford(graph, source, policy, g=g, feature_provider=provider)


def measure_inference_cost(policy: ModelPolicy, X: np.ndarray, repeats: int = 5) -> float:
    """Median seconds for one batched scoring call over ``X`` (warm-up discarded)."""
    if X.shape[0] == 0:
        return 0.0
    policy.score(X)  # warm-up
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        policy.score(X)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))
