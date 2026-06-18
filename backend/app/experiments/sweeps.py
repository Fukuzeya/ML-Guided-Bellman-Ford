"""Named parameter sweeps over the synthetic graph factors (paper §4.2).

Each sweep returns a list of :class:`GenSpec` so the CLI can build, train, and benchmark a controlled
family of graphs. ``small`` is the fast exit-gate sweep; ``scaling`` drives the break-even crossover;
the factor sweeps isolate one structural variable at a time.
"""

from __future__ import annotations

from app.graph.synthetic import GenSpec

# Train graphs are deliberately distinct seeds from test graphs so nothing leaks across the split.


def small(seed: int = 0) -> list[GenSpec]:
    """A handful of modest graphs spanning a small-to-medium size range (fast)."""
    return [
        GenSpec(n=n, density=0.06, neg_fraction=0.3, seed=seed + i)
        for i, n in enumerate((40, 80, 160, 320))
    ]


def scaling(seed: int = 0) -> list[GenSpec]:
    """Sizes spanning the break-even region to expose the net-speedup crossover."""
    return [
        GenSpec(n=n, density=0.05, neg_fraction=0.3, seed=seed + i)
        for i, n in enumerate((50, 100, 200, 400, 800, 1600))
    ]


def density(seed: int = 0) -> list[GenSpec]:
    """Fixed size, varied density."""
    return [
        GenSpec(n=300, density=d, neg_fraction=0.3, seed=seed + i)
        for i, d in enumerate((0.02, 0.05, 0.1, 0.2))
    ]


def negfrac(seed: int = 0) -> list[GenSpec]:
    """Fixed size/density, varied negative-edge fraction."""
    return [
        GenSpec(n=300, density=0.06, neg_fraction=f, seed=seed + i)
        for i, f in enumerate((0.0, 0.15, 0.3, 0.45))
    ]


SWEEPS = {
    "small": small,
    "scaling": scaling,
    "density": density,
    "negfrac": negfrac,
}
