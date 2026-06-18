"""Paired experiment runner.

Every algorithm is run on the *same* source instances so comparisons are paired (paper §4.9): a
warm-up run is discarded, timed runs are repeated and the median total time is kept, while the
platform-independent work counters (relaxation attempts, passes) are deterministic and read once. The
proposed RF/LR-guided method, all deterministic baselines, and the offline oracle pass through the
single algorithm registry, so nothing escapes the shared relaxation core.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core.algorithms import BASELINES, run_baseline
from app.core.metrics import RunResult
from app.graph.graph import Graph
from app.ml.inference import guided_run
from app.ml.train import ModelPolicy


@dataclass
class Instance:
    """One (graph, source) benchmark point with a human-readable graph id."""

    graph: Graph
    source: int
    graph_id: str
    meta: dict


def _timed(fn, repeats: int) -> tuple[RunResult, float]:
    """Run ``fn`` once to warm up, then ``repeats`` times; return (result, median seconds)."""
    fn()  # warm-up (also triggers any JIT compile)
    times = []
    res = None
    for _ in range(max(repeats, 1)):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    assert res is not None
    return res, float(np.median(times))


def run_instance(
    inst: Instance,
    policies: dict[str, ModelPolicy] | None = None,
    g: int = 4,
    repeats: int = 3,
    include_oracle: bool = True,
) -> list[dict]:
    """Run all algorithms on one instance and return one summary row per algorithm."""
    rows: list[dict] = []
    runners: dict[str, callable] = {name: (lambda n=name: run_baseline(n, inst.graph, inst.source))
                                    for name in BASELINES}
    if include_oracle:
        runners["oracle"] = lambda: run_baseline("oracle", inst.graph, inst.source)
    if policies:
        for key, pol in policies.items():
            runners[f"mlbf_{key}"] = lambda p=pol: guided_run(inst.graph, inst.source, p, g=g)

    for _name, fn in runners.items():
        res, median_time = _timed(fn, repeats)
        row = res.summary()
        row["wall_time"] = median_time
        row["graph_id"] = inst.graph_id
        row["n"] = inst.graph.n
        row["m"] = inst.graph.m
        row.update({f"meta_{k}": v for k, v in inst.meta.items()})
        rows.append(row)
    return rows


def paired_runs(
    instances: list[Instance],
    policies: dict[str, ModelPolicy] | None = None,
    g: int = 4,
    repeats: int = 3,
) -> pd.DataFrame:
    """Run every algorithm on every instance; return a tidy results frame."""
    all_rows: list[dict] = []
    for inst in instances:
        all_rows.extend(run_instance(inst, policies=policies, g=g, repeats=repeats))
    return pd.DataFrame(all_rows)
