"""Paired statistical analysis (paper §4.10).

Because every algorithm is evaluated on the same source instances, comparisons are paired. Central
tendency is reported as medians with bootstrap confidence intervals (runtime distributions are skewed).
Each baseline-vs-proposed comparison uses the Wilcoxon signed-rank test; p-values are corrected across
baselines with Holm-Bonferroni; and a rank-biserial effect size accompanies every test so statistical
significance is never mistaken for practical significance. A result supports the method only when it is
both significant after correction and large enough to matter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def bootstrap_median_ci(
    x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Median of ``x`` with a percentile bootstrap CI: returns ``(median, lo, hi)``."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.median(rng.choice(x, size=(n_boot, x.size), replace=True), axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.median(x)), float(lo), float(hi)


def rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial effect size from paired differences (-1..1)."""
    d = diff[diff != 0]
    if d.size == 0:
        return 0.0
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    r_pos = ranks[d > 0].sum()
    r_neg = ranks[d < 0].sum()
    total = ranks.sum()
    return float((r_pos - r_neg) / total)


def holm_bonferroni(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, preserving input order."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvalues[idx]
        running = max(running, val)
        adjusted[idx] = min(running, 1.0)
    return adjusted.tolist()


def paired_comparison(
    df: pd.DataFrame,
    metric: str,
    proposed: str,
    baselines: list[str],
    key: tuple[str, str] = ("graph_id", "source"),
    seed: int = 0,
) -> pd.DataFrame:
    """Compare ``proposed`` against each baseline on ``metric`` over paired instances.

    Lower ``metric`` is better (attempts / wall_time). Returns one row per baseline with the paired
    median difference + CI, Wilcoxon p (Holm-corrected), effect size, and a win flag.
    """
    pivot = df.pivot_table(index=list(key), columns="algorithm", values=metric, aggfunc="median")
    rows: list[dict] = []
    raw_p: list[float] = []
    for b in baselines:
        if proposed not in pivot or b not in pivot:
            continue
        pair = pivot[[proposed, b]].dropna()
        prop = pair[proposed].to_numpy()
        base = pair[b].to_numpy()
        diff = base - prop  # positive => proposed used less work (better)
        med, lo, hi = bootstrap_median_ci(diff, seed=seed)
        try:
            _, p = wilcoxon(prop, base, zero_method="wilcox", alternative="two-sided")
        except ValueError:
            p = 1.0  # all-zero differences
        rows.append({
            "baseline": b,
            "metric": metric,
            "n_pairs": len(pair),
            "proposed_median": float(np.median(prop)),
            "baseline_median": float(np.median(base)),
            "median_diff": med,
            "ci_lo": lo,
            "ci_hi": hi,
            "effect_size_rank_biserial": rank_biserial(diff),
            "p_raw": float(p),
        })
        raw_p.append(float(p))
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm_bonferroni(raw_p)
        out["significant"] = out["p_holm"] < 0.05
        out["proposed_better_median"] = out["median_diff"] > 0
    return out
