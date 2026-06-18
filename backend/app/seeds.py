"""Reproducibility helpers: deterministic RNGs and content-addressed scenario IDs.

Every random draw in the project must originate from :func:`rng` so that a single seed reproduces an
entire experiment. Scenario IDs are hashes of their generating parameters, so the same knobs always
name the same graph and results are traceable to the exact configuration that produced them.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import numpy as np


def rng(seed: int) -> np.random.Generator:
    """A NumPy ``Generator`` seeded deterministically (PCG64)."""
    return np.random.default_rng(seed)


def seed_everything(seed: int) -> None:
    """Seed Python's ``random`` and NumPy's legacy global state for any third-party code that uses them."""
    random.seed(seed)
    np.random.seed(seed % (2**32))


def scenario_id(params: dict[str, Any]) -> str:
    """A short, stable ID derived from a scenario's parameters.

    Keys are sorted so logically identical configs hash identically regardless of insertion order.
    """
    blob = json.dumps(params, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:12]
