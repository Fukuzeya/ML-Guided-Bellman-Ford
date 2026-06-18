"""Negative-cycle / defined-solution characterisation (paper §4.3).

Run *before* the performance experiments: if model-inconsistency cycles are common, that reshapes how
the application must be framed, so the prevalence is reported as a measured outcome regardless of
direction. For a chosen Eastern-Highlands region this computes the strongly-connected condensation,
counts components carrying a negative cycle, and reports, over a sample of sources, the fraction with a
defined shortest-path solution — for both the consistent (finite-horizon) and the deliberately
inconsistent (cyclic-time + wind-shear-harvest) airspace builds.
"""

from __future__ import annotations

import argparse

import networkx as nx
import numpy as np

from app.core.negcycle import defined_solution, find_negative_cycle
from app.graph.graph import Graph
from app.graph.state_expanded import REGION_PROFILES, AirspaceSpec, build_state_expanded
from app.logging import configure_logging


def _scc_stats(graph: Graph) -> dict:
    """SCC condensation stats: component count and the size of the largest component."""
    g = nx.DiGraph()
    g.add_nodes_from(range(graph.n))
    g.add_edges_from(zip(graph.tail.tolist(), graph.head.tolist(), strict=False))
    sccs = list(nx.strongly_connected_components(g))
    sizes = sorted((len(c) for c in sccs), reverse=True)
    return {"n_sccs": len(sccs), "largest_scc": sizes[0] if sizes else 0}


def characterise(region: str, seed: int = 1, n_sources: int = 40) -> dict:
    """Characterise one region's consistent and inconsistent airspace builds."""
    rng = np.random.default_rng(seed)
    out: dict = {"region": region}
    for label, inject in (("consistent", False), ("inconsistent", True)):
        ag = build_state_expanded(
            AirspaceSpec(region=region, grid=7, alt_layers=3, time_buckets=4,
                         battery_buckets=4, seed=seed, inject_inconsistency=inject)
        )
        g = ag.graph
        srcs = rng.integers(0, g.n, size=min(n_sources, g.n))
        defined = float(np.mean([defined_solution(g, int(s)) for s in srcs]))
        rep = find_negative_cycle(g, source=None)
        out[label] = {
            "n": g.n,
            "m": g.m,
            "neg_fraction": round(g.negative_fraction, 3),
            "defined_solution_fraction": round(defined, 3),
            "has_negative_cycle": rep is not None,
            "cycle_dominant_term": None if rep is None else rep.dominant_term,
            "cycle_total_cost": None if rep is None else round(rep.total_cost, 2),
            **_scc_stats(g),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(prog="negcycle-characterise")
    parser.add_argument("--scenario", choices=list(REGION_PROFILES), default="chimanimani")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sources", type=int, default=40)
    args = parser.parse_args(argv)

    result = characterise(args.scenario, seed=args.seed, n_sources=args.sources)
    print(f"\n=== Negative-cycle / defined-solution characterisation: {result['region']} ===")
    for label in ("consistent", "inconsistent"):
        r = result[label]
        print(f"\n[{label}] n={r['n']} m={r['m']} neg_fraction={r['neg_fraction']}")
        print(f"  defined-solution fraction : {r['defined_solution_fraction']}")
        print(f"  reachable negative cycle  : {r['has_negative_cycle']}"
              + (f" (driven by '{r['cycle_dominant_term']}', loop cost {r['cycle_total_cost']})"
                 if r["has_negative_cycle"] else ""))
        print(f"  SCCs={r['n_sccs']} largest_SCC={r['largest_scc']}")
    print("\nInterpretation: a reachable negative cycle is a COST-MODEL inconsistency signal - the route"
          "\nis rejected and re-planned, not flown. It is never physical free energy.")


if __name__ == "__main__":
    main()
