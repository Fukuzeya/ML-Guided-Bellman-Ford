"""Per-run instrumentation and the result record returned by every algorithm.

The decomposition of time into phases is not decoration: correctness-invariant #6 forbids any speedup
claim that hides feature-extraction or inference cost, so ``T_total`` is always reported as the sum
``T_static + T_inference + T_guided + T_convergence + T_verification``. ``attempts`` (relaxation
attempts) is the platform-independent headline work measure used throughout the study.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

# The five phases of the overhead model (paper §3.9). Baselines populate only the BF-relevant ones.
PHASES: tuple[str, ...] = ("static", "inference", "guided", "convergence", "verification")


@dataclass
class RunResult:
    """Outcome of a single shortest-path computation.

    ``dist``/``pred`` are the exact result (or the state at the point a reachable negative cycle was
    certified). All work counters are platform-independent; ``phase_times`` is wall-clock seconds.
    """

    algorithm: str
    source: int
    dist: np.ndarray
    pred: np.ndarray
    attempts: int = 0
    relaxations: int = 0
    passes: int = 0  # productive passes k
    negative_cycle: bool = False
    phase_times: dict[str, float] = field(default_factory=lambda: dict.fromkeys(PHASES, 0.0))
    guidance_attempts: int = 0  # relaxation attempts spent in the guided phase
    extra: dict = field(default_factory=dict)

    @property
    def total_time(self) -> float:
        """Full end-to-end time — the only time figure permitted in speedup claims."""
        return float(sum(self.phase_times.values()))

    @property
    def guidance_overhead(self) -> float:
        """T_static + T_inference: the cost the relaxation savings must beat (feasibility condition)."""
        return self.phase_times.get("static", 0.0) + self.phase_times.get("inference", 0.0)

    def summary(self) -> dict:
        """Flat, JSON-friendly view for logging / CSV rows."""
        row = {
            "algorithm": self.algorithm,
            "source": self.source,
            "attempts": self.attempts,
            "relaxations": self.relaxations,
            "passes": self.passes,
            "negative_cycle": self.negative_cycle,
            "total_time": self.total_time,
            "guidance_overhead": self.guidance_overhead,
        }
        row.update({f"t_{k}": v for k, v in self.phase_times.items()})
        return row


class PhaseTimer:
    """Accumulates wall-clock time into named phases via a context manager.

    Uses ``perf_counter`` for monotonic high-resolution timing. Designed so a run can be timed phase
    by phase and the totals folded straight into a :class:`RunResult`.
    """

    def __init__(self) -> None:
        self.times: dict[str, float] = dict.fromkeys(PHASES, 0.0)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if name not in self.times:
            self.times[name] = 0.0
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.times[name] += time.perf_counter() - t0
