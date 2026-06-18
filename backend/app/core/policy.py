"""The pluggable policy interface that the guided phase consumes.

A policy answers exactly one question per pass: *given the current features, in what order should the
edges be relaxed?* It returns a per-edge priority score; the guided phase relaxes in descending score
order. A policy can never read or write a distance, so by construction it can only influence ordering
(correctness-invariant #1). Trained ML models, fixed hand-crafted orders, the offline oracle, and a
deliberately adversarial policy all implement this one method, which is why they slot into the same
guided loop and produce a fair comparison.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Policy(Protocol):
    """Anything that can score edges for relaxation priority.

    ``score`` receives the static + dynamic feature matrix for the current pass and returns a
    ``float64[m]`` priority (higher = relax earlier). It must be a pure function of features.
    """

    name: str

    def score(self, features: np.ndarray) -> np.ndarray:  # pragma: no cover - protocol
        ...


class StaticScorePolicy:
    """A policy whose ordering is a fixed function of a single precomputed score vector.

    Used for the hand-crafted static orders (weight-ascending, negative-first, descent-first) and as
    the wrapper for an oracle's offline order. The same vector is returned every pass, so the guided
    schedule is deterministic.
    """

    def __init__(self, name: str, scores: np.ndarray) -> None:
        self.name = name
        self._scores = np.asarray(scores, dtype=np.float64)

    def score(self, features: np.ndarray) -> np.ndarray:
        return self._scores


class AdversarialPolicy:
    """A worst-case / random policy used in tests to prove correctness is policy-independent.

    It returns arbitrary (optionally reversed-productive) scores. The proposed method must still
    return exact distances under it — that is the whole safety claim.
    """

    def __init__(self, m: int, seed: int = 0, mode: str = "random") -> None:
        self.name = f"adversarial-{mode}"
        self._mode = mode
        self._rng = np.random.default_rng(seed)
        self._m = m

    def score(self, features: np.ndarray) -> np.ndarray:
        if self._mode == "reverse":
            # Strictly descending, i.e. relax edges in reverse index order every pass.
            return -np.arange(self._m, dtype=np.float64)
        return self._rng.random(self._m)
