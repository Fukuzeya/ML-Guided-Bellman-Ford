"""Feature extraction for the relaxation-productivity policy (paper Table 3.2).

Features are partitioned by *when* they can be computed and *what they cost*:

* **Static** (graph- and edge-level) — computed once in an ``O(|V| + |E|)`` pre-pass and reused.
* **Dynamic iteration-level** — pass index and the previous pass's change statistics, each ``O(1)``
  from counters the relaxation loop already maintains (the hard constraint of Table 3.2).
* **Distance-state** — per-edge flags read from the live ``dist`` array during the inference pass,
  adding no *extra* full scan beyond the one already needed to score edges.

The column order is fixed (:data:`FEATURE_COLUMNS`) so a model trained on one graph scores another
identically. Energy-term columns are zero-filled for graphs without a cost breakdown, keeping the
feature vector shape constant across the synthetic and airspace datasets.
"""

from __future__ import annotations

import numpy as np

from app.graph.graph import COST_TERMS, Graph

FEATURE_COLUMNS: tuple[str, ...] = (
    # edge-level static
    "weight", "abs_weight", "is_negative",
    "tail_outdeg", "tail_indeg", "head_outdeg", "head_indeg",
    # graph-level static (broadcast)
    "log_n", "density", "neg_fraction", "mean_weight", "std_weight",
    # energy terms (zero if absent)
    *(f"term_{t}" for t in COST_TERMS),
    # dynamic iteration-level (broadcast, O(1))
    "pass_index", "frac_changed_prev", "n_success_prev_frac",
    # distance-state (per edge, read during inference pass)
    "tail_finite", "head_finite", "tail_updated_last", "head_updated_last",
)
N_FEATURES = len(FEATURE_COLUMNS)

# Which family each feature belongs to, so the dashboard can group importances by *when* and *at what
# cost* a feature is computed (paper Table 3.2 / objective 1). Dynamic and distance-state features are
# O(1) per pass / read during the scoring pass — they add no extra O(|E|) scan.
_GRAPH_STATIC = {"log_n", "density", "neg_fraction", "mean_weight", "std_weight"}
_DYNAMIC = {"pass_index", "frac_changed_prev", "n_success_prev_frac"}
_DISTANCE_STATE = {"tail_finite", "head_finite", "tail_updated_last", "head_updated_last"}


def feature_family(col: str) -> str:
    """Map a feature column to its family label used by the interpretability view."""
    if col in _GRAPH_STATIC:
        return "graph-level static"
    if col in _DYNAMIC:
        return "dynamic (O(1)/pass)"
    if col in _DISTANCE_STATE:
        return "distance-state (read in-pass)"
    return "edge-level static"  # weights, degrees, and per-edge energy terms


FEATURE_FAMILIES: dict[str, str] = {c: feature_family(c) for c in FEATURE_COLUMNS}


class FeatureProvider:
    """Builds the per-pass feature matrix for one graph.

    ``prepare`` precomputes the static block (timed as ``T_static`` by the caller). ``features`` then
    assembles the full matrix each pass by stacking the cached static block with the cheap dynamic and
    distance-state columns. Per-pass feature matrices can optionally be recorded for label collection.
    """

    def __init__(self, graph: Graph, record: bool = False) -> None:
        self.graph = graph
        self.record = record
        self.recorded: list[np.ndarray] = []
        self._static: np.ndarray | None = None
        self._prev_dist: np.ndarray | None = None

    def prepare(self) -> None:
        """Compute the static edge- and graph-level block once."""
        g = self.graph
        m = g.m
        out_start, _ = g.out_adjacency()
        outdeg = np.diff(out_start).astype(np.float64)
        indeg = np.bincount(g.head, minlength=g.n).astype(np.float64)

        cols = [
            g.weight,
            np.abs(g.weight),
            (g.weight < 0).astype(np.float64),
            outdeg[g.tail],
            indeg[g.tail],
            outdeg[g.head],
            indeg[g.head],
            np.full(m, np.log1p(g.n)),
            np.full(m, g.density),
            np.full(m, g.negative_fraction),
            np.full(m, float(g.weight.mean()) if m else 0.0),
            np.full(m, float(g.weight.std()) if m else 0.0),
        ]
        if g.cost_terms is not None:
            cols.extend(g.cost_terms[:, i] for i in range(len(COST_TERMS)))
        else:
            cols.extend(np.zeros(m) for _ in COST_TERMS)
        self._static = np.column_stack(cols).astype(np.float64)
        self._prev_dist = None

    def features(
        self, pass_index: int, frac_changed_prev: float, n_success_prev: int, dist: np.ndarray
    ) -> np.ndarray:
        """Assemble the full feature matrix for the current pass."""
        if self._static is None:
            self.prepare()
        assert self._static is not None
        g = self.graph
        m = g.m

        finite = np.isfinite(dist)
        if self._prev_dist is None:
            updated = np.zeros(g.n, dtype=np.float64)
        else:
            updated = (dist != self._prev_dist).astype(np.float64)
        self._prev_dist = dist.copy()

        dynamic = np.column_stack(
            [
                np.full(m, float(pass_index)),
                np.full(m, float(frac_changed_prev)),
                np.full(m, (n_success_prev / m) if m else 0.0),
                finite[g.tail].astype(np.float64),
                finite[g.head].astype(np.float64),
                updated[g.tail],
                updated[g.head],
            ]
        )
        mat = np.concatenate([self._static, dynamic], axis=1)
        if self.record:
            self.recorded.append(mat.copy())
        return mat
