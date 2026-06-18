"""Headless experiment CLI — the P0-P3 exit gate.

``python -m app.experiments.cli run --sweep small --seed 7`` builds a graph-disjoint train/test split,
trains the LR/RF policies on the train graphs, benchmarks every algorithm on the held-out test graphs,
writes ``results.csv`` + a LaTeX stats table + three 300-dpi figures, and prints the honest-overhead
verdict: where the method loses (small graphs) and the amortised regime where it can win.
"""

from __future__ import annotations

import argparse
import logging

from app.config import DISCLAIMER, get_settings
from app.experiments import export
from app.experiments.runner import Instance, paired_runs
from app.experiments.splits import stratified_sources
from app.experiments.stats import paired_comparison
from app.experiments.sweeps import SWEEPS
from app.graph.synthetic import make_graph
from app.logging import configure_logging
from app.ml.registry import save_policies
from app.ml.train import train_from_graphs
from app.seeds import seed_everything

log = logging.getLogger("safeair.cli")


def _build_instances(specs, n_sources: int, seed: int) -> list[Instance]:
    insts: list[Instance] = []
    for spec in specs:
        graph = make_graph(spec)
        sources = stratified_sources(graph, n_sources, seed=seed)
        for s in sources:
            insts.append(Instance(graph=graph, source=s, graph_id=f"{spec.kind}_n{spec.n}_s{spec.seed}",
                                  meta={"n": spec.n, "density": spec.density,
                                        "neg_fraction": spec.neg_fraction}))
    return insts


def _honest_verdict(df) -> str:
    """Build the per-size honest-overhead verdict comparing the RF-guided method to the baselines."""
    lines = ["", "=== HONEST OVERHEAD VERDICT (median over test sources) ===",
             f"{'n':>6} {'std_attempts':>13} {'es_attempts':>12} {'rf_attempts':>12} "
             f"{'rf_time_ms':>11} {'es_time_ms':>11} {'overhead_ms':>12} {'net_vs_es':>10}"]
    for n in sorted(df["n"].unique()):
        sub = df[df["n"] == n]

        def med(algo, col, sub=sub):
            v = sub[sub["algorithm"] == algo][col]
            return float(v.median()) if len(v) else float("nan")

        std_a = med("standard_bf", "attempts")
        es_a = med("early_stopping_bf", "attempts")
        rf_a = med("mlbf_rf", "attempts")
        rf_t = med("mlbf_rf", "wall_time") * 1e3
        es_t = med("early_stopping_bf", "wall_time") * 1e3
        overhead = (med("mlbf_rf", "t_static") + med("mlbf_rf", "t_inference")) * 1e3
        net = "WIN" if rf_t < es_t else "lose"
        lines.append(f"{n:>6} {std_a:>13.0f} {es_a:>12.0f} {rf_a:>12.0f} "
                     f"{rf_t:>11.2f} {es_t:>11.2f} {overhead:>12.2f} {net:>10}")
    lines += [
        "",
        "Reading: vs textbook Standard BF (always |V|-1 passes) the guided method removes most work;",
        "vs the near-free early-stopping / SPFA baselines it must also beat T_static + T_inference, so",
        "it is expected to LOSE on small graphs. In the amortised hub->many-clinics regime the static",
        "features and trained policy are reused, so marginal per-query overhead is T_inference alone.",
    ]
    return "\n".join(lines)


def cmd_run(args: argparse.Namespace) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    seed_everything(args.seed)

    sweep_fn = SWEEPS[args.sweep]
    train_specs = sweep_fn(args.seed)
    test_specs = sweep_fn(args.seed + 500)  # graph-disjoint: different seeds => different graphs

    log.info("building train graphs + collecting on-policy data", extra={"extra": {"sweep": args.sweep}})
    train_pairs = []
    for spec in train_specs:
        g = make_graph(spec)
        for s in stratified_sources(g, args.train_sources, seed=args.seed):
            train_pairs.append((g, s))
    trained = train_from_graphs(train_pairs, g=args.g, rounds=args.rounds, seed=args.seed)
    log.info("trained policies", extra={"extra": {"metrics": trained.metrics}})
    save_policies(trained, tag=f"{args.sweep}_{args.seed}", extra={"sweep": args.sweep})

    instances = _build_instances(test_specs, args.test_sources, seed=args.seed + 1)
    policies = {"lr": trained.lr, "rf": trained.rf}
    log.info("running paired benchmark", extra={"extra": {"instances": len(instances)}})
    df = paired_runs(instances, policies=policies, g=args.g, repeats=args.repeats)

    csv_path = export.write_csv(df)
    baselines = ["standard_bf", "early_stopping_bf", "spfa", "static_weight_asc", "johnson_dijkstra"]
    stats_attempts = paired_comparison(df, "attempts", "mlbf_rf", baselines, seed=args.seed)
    tex_path = export.write_latex_table(stats_attempts)
    f1 = export.figure_attempts(df)
    f2 = export.figure_overhead(df)
    f3 = export.figure_scaling(df)

    print(_honest_verdict(df))
    print("\n=== PAIRED STATS (attempts; proposed = mlbf_rf; Holm-corrected) ===")
    if not stats_attempts.empty:
        cols = ["baseline", "proposed_median", "baseline_median", "median_diff", "p_holm",
                "significant", "effect_size_rank_biserial"]
        print(stats_attempts[cols].to_string(index=False))
    print("\nModel metrics:", {"lr_auc": round(trained.metrics["lr"]["roc_auc"], 3),
                               "rf_auc": round(trained.metrics["rf"]["roc_auc"], 3),
                               "imbalance": round(trained.metrics["imbalance_ratio"], 1)})

    print(_oracle_regret(df))
    print(_feature_importance(trained))

    print(f"\nArtefacts: {csv_path}\n           {tex_path}\n           {f1}\n           {f2}\n           {f3}")
    print(f"\n{DISCLAIMER}")


def _oracle_regret(df) -> str:
    """Fraction of the achievable ordering benefit (Standard BF - Oracle) that RF-guided captures.

    Reported per graph size as median over sources of (std - rf) / (std - oracle); ~1.0 means the
    learned schedule is near-optimal in ordering, separating 'ordering cannot help' from 'policy failed'.
    """
    lines = ["", "=== ORACLE-REGRET (fraction of achievable benefit captured by mlbf_rf) ==="]
    for n in sorted(df["n"].unique()):
        sub = df[df["n"] == n]

        def med(algo, sub=sub):
            v = sub[sub["algorithm"] == algo]["attempts"]
            return float(v.median()) if len(v) else float("nan")

        std, orc, rf = med("standard_bf"), med("oracle"), med("mlbf_rf")
        denom = std - orc
        frac = (std - rf) / denom if denom > 0 else float("nan")
        lines.append(f"  n={n:>5}: captured {frac * 100:6.1f}%   (oracle={orc:.0f}, rf={rf:.0f}, std={std:.0f})")
    return "\n".join(lines)


def _feature_importance(trained) -> str:
    """Top RF feature importances — answers 'which features predict productive relaxations?' (RQ1)."""
    from app.ml.interpret import impurity_importance

    imp = impurity_importance(trained.rf.model)
    if not imp:
        return ""
    top = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:8]
    lines = ["", "=== TOP RANDOM-FOREST FEATURE IMPORTANCES (RQ1) ==="]
    lines += [f"  {name:<22} {val:.3f}" for name, val in top]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = argparse.ArgumentParser(prog="safeair-experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="train + benchmark + export")
    run.add_argument("--sweep", choices=list(SWEEPS), default="small")
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--g", type=int, default=4, help="guided-pass budget")
    run.add_argument("--rounds", type=int, default=2, help="DAgger on-policy collection rounds")
    run.add_argument("--repeats", type=int, default=3, help="timed repeats per run")
    run.add_argument("--train-sources", type=int, default=4)
    run.add_argument("--test-sources", type=int, default=5)
    run.set_defaults(func=cmd_run)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
