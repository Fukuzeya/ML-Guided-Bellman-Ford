"""Export results to CSV, LaTeX, and publication-ready figures (300 dpi, colour-blind-safe).

These are the reproducible artefacts a paper or defence needs: a tidy results table, Holm-corrected
statistics as a LaTeX table, and three figures that tell the honest story — work by algorithm, the
phase-decomposed overhead of the proposed method, and the net-speedup scaling crossover.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / server-safe
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

logging.getLogger("matplotlib").setLevel(logging.WARNING)  # silence categorical-units chatter

from app.config import get_settings  # noqa: E402
from app.core.metrics import PHASES  # noqa: E402

# Okabe-Ito colour-blind-safe palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
DPI = 300


def _results_dir() -> Path:
    s = get_settings()
    s.ensure_dirs()
    return s.results_dir


def write_csv(df: pd.DataFrame, name: str = "results.csv") -> Path:
    """Write the tidy results frame."""
    path = _results_dir() / name
    df.to_csv(path, index=False)
    return path


def write_latex_table(stats_df: pd.DataFrame, name: str = "stats_table.tex") -> Path:
    """Write the paired-statistics table as LaTeX."""
    path = _results_dir() / name
    cols = [c for c in ("baseline", "metric", "n_pairs", "proposed_median", "baseline_median",
                        "median_diff", "ci_lo", "ci_hi", "effect_size_rank_biserial", "p_holm",
                        "significant") if c in stats_df.columns]
    body = stats_df[cols] if cols else stats_df
    path.write_text(body.to_latex(index=False, float_format="%.4g",
                                  caption="Paired comparison of the proposed policy against each "
                                          "baseline (Holm-Bonferroni corrected).",
                                  label="tab:stats"))
    return path


def figure_attempts(df: pd.DataFrame, name: str = "fig_attempts.png") -> Path:
    """Median relaxation attempts per algorithm — the platform-independent work headline."""
    med = df.groupby("algorithm")["attempts"].median().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(med.index, med.to_numpy(), color=PALETTE[0])
    ax.set_xlabel("median relaxation attempts (log scale)")
    ax.set_xscale("log")
    ax.set_title("Work by algorithm (lower is better)")
    fig.text(0.01, 0.01, "One-line takeaway: standard BF always pays |V|-1 full passes; the guided "
                         "method and SPFA avoid most of that.", fontsize=7)
    fig.tight_layout()
    path = _results_dir() / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def figure_overhead(df: pd.DataFrame, proposed: str = "mlbf_rf", name: str = "fig_overhead.png") -> Path:
    """Stacked phase-time decomposition of the proposed method vs graph size (honest overhead)."""
    sub = df[df["algorithm"] == proposed].groupby("n")[[f"t_{p}" for p in PHASES]].median()
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = None
    for i, p in enumerate(PHASES):
        vals = sub[f"t_{p}"].to_numpy()
        ax.bar(sub.index.astype(str), vals, bottom=bottom, label=p, color=PALETTE[i % len(PALETTE)])
        bottom = vals if bottom is None else bottom + vals
    ax.set_xlabel("graph size |V|")
    ax.set_ylabel("median time (s)")
    ax.set_title(f"Honest overhead decomposition: {proposed}")
    ax.legend(fontsize=7)
    fig.text(0.01, 0.01, "One-line takeaway: T_static + T_inference is the overhead the relaxation "
                         "savings must beat (R > T_static + T_inference).", fontsize=7)
    fig.tight_layout()
    path = _results_dir() / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def figure_scaling(
    df: pd.DataFrame,
    proposed: str = "mlbf_rf",
    reference: str = "early_stopping_bf",
    name: str = "fig_scaling.png",
) -> Path:
    """Net wall-time vs graph size for proposed vs a reference baseline, with the crossover visible."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, algo in enumerate((proposed, reference, "standard_bf")):
        s = df[df["algorithm"] == algo].groupby("n")["wall_time"].median()
        if not s.empty:
            ax.plot(s.index, s.to_numpy(), marker="o", label=algo, color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel("graph size |V|")
    ax.set_ylabel("median wall time (s)")
    ax.set_yscale("log")
    ax.set_title("Net runtime scaling (where lines cross = break-even)")
    ax.legend(fontsize=8)
    fig.text(0.01, 0.01, "One-line takeaway: the method is expected to lose on small graphs and only "
                         "repay its overhead as size grows / queries amortise.", fontsize=7)
    fig.tight_layout()
    path = _results_dir() / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
