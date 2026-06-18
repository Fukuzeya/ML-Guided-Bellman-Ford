"""Class-imbalance handling for productivity labels.

Productive relaxations become rare in later passes, so a naive classifier can score well by always
predicting the majority class. The imbalance ratio is reported, and training uses balanced class
weights (and optionally balanced resampling) so metrics reflect genuine signal, not the prior.
"""

from __future__ import annotations

import numpy as np


def imbalance_ratio(y: np.ndarray) -> float:
    """Ratio of majority to minority class count (1.0 = perfectly balanced; large = skewed)."""
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        return float("inf")
    return max(pos, neg) / min(pos, neg)


def balanced_resample(
    X: np.ndarray, y: np.ndarray, seed: int = 0, max_ratio: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Undersample the majority class so its count is at most ``max_ratio`` times the minority's."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return X, y
    minority, majority = (pos_idx, neg_idx) if len(pos_idx) <= len(neg_idx) else (neg_idx, pos_idx)
    keep_major = min(len(majority), int(len(minority) * max_ratio))
    majority_sample = rng.choice(majority, size=keep_major, replace=False)
    idx = np.concatenate([minority, majority_sample])
    rng.shuffle(idx)
    return X[idx], y[idx]
