"""Service layer shared by the REST API, the WebSocket streamer, and the task worker.

Builds graphs from validated specs (with a small in-process cache so the same scenario is not rebuilt
per request), runs paired benchmarks, persists results, and exposes cycle forensics, characterisation,
training, and the race trace. Keeping this logic here — not in routers — means the worker executes the
exact same code paths as a synchronous request.
"""

from __future__ import annotations

from typing import Any

from app.config import DISCLAIMER, get_settings
from app.core.algorithms import BASELINES, UI_BASELINES, run_baseline
from app.core.negcycle import find_negative_cycle
from app.core.race import RaceTrace, trace_guided, trace_standard_bf
from app.experiments.splits import stratified_sources
from app.experiments.stats import paired_comparison
from app.graph.graph import Graph
from app.graph.state_expanded import AirspaceSpec, build_state_expanded
from app.graph.synthetic import GenSpec, make_graph
from app.ml.features import FeatureProvider
from app.ml.inference import guided_run
from app.seeds import scenario_id

# --- graph construction + cache -------------------------------------------------------------------

_GRAPH_CACHE: dict[str, Graph] = {}
_CACHE_LIMIT = 16


def _spec_key(spec: dict[str, Any]) -> str:
    return scenario_id(spec)


def safe_policy(model_tag: str | None, which: str = "rf"):
    """Load a trained policy, tolerating a missing file (e.g. wiped on redeploy, or stale registry).

    Returns ``(policy, warning)``: ``policy`` is ``None`` if no tag is given or the model cannot be
    loaded, in which case ``warning`` explains it so callers can degrade to baselines instead of 500ing.
    """
    if not model_tag:
        return None, None
    try:
        from app.ml.registry import load_policy
        return load_policy(model_tag, which), None
    except Exception:
        return None, f"model '{model_tag}' is not available (retrain it); showing baselines only"


def build_graph(spec: dict[str, Any]) -> tuple[Graph, str]:
    """Build (or fetch cached) graph from a validated spec dict. Returns ``(graph, scenario_id)``."""
    key = _spec_key(spec)
    if key in _GRAPH_CACHE:
        return _GRAPH_CACHE[key], key
    kind = spec.get("kind")
    if kind == "synthetic":
        graph = make_graph(GenSpec(
            n=spec["n"], density=spec["density"], neg_fraction=spec["neg_fraction"],
            seed=spec["seed"], cycle=spec.get("cycle", "off"),
            altitude_variation=spec.get("altitude_variation", 1.0),
        ))
    elif kind == "airspace":
        graph = build_state_expanded(AirspaceSpec(
            region=spec["region"], grid=spec["grid"], alt_layers=spec["alt_layers"],
            time_buckets=spec["time_buckets"], battery_buckets=spec["battery_buckets"],
            seed=spec["seed"], inject_inconsistency=spec.get("inject_inconsistency", False),
        )).graph
    else:
        raise ValueError(f"unknown spec kind: {kind}")
    if len(_GRAPH_CACHE) >= _CACHE_LIMIT:
        _GRAPH_CACHE.pop(next(iter(_GRAPH_CACHE)))
    _GRAPH_CACHE[key] = graph
    return graph, key


def scenario_summary(graph: Graph, spec: dict[str, Any], key: str) -> dict[str, Any]:
    return {
        "scenario_id": key,
        "kind": spec.get("kind", "?"),
        "n": graph.n,
        "m": graph.m,
        "density": round(graph.density, 5),
        "negative_fraction": round(graph.negative_fraction, 4),
        "params": spec,
    }


# --- benchmark ------------------------------------------------------------------------------------


def run_benchmark(
    spec: dict[str, Any],
    sources: list[int] | None,
    n_sources: int,
    algorithms: list[str] | None,
    model_tag: str | None,
    g: int,
    repeats: int,
    seed: int = 0,
    which: str = "rf",
) -> dict[str, Any]:
    """Run a paired benchmark and return scenario, per-run rows, and Holm-corrected stats.

    ``which`` selects the guided policy (the lighter LR has far cheaper per-pass inference than RF, so
    its wall-time break-even against the classical baselines appears at a much smaller graph size).
    """
    import time


    graph, key = build_graph(spec)
    if sources is None:
        sources = stratified_sources(graph, n_sources, seed=seed)

    algo_names = algorithms or [*UI_BASELINES]
    policy, _warn = safe_policy(model_tag, which)

    rows: list[dict[str, Any]] = []
    for src in sources:
        for name in algo_names:
            t0 = time.perf_counter()
            res = run_baseline(name, graph, src)
            wall = time.perf_counter() - t0
            row = res.summary()
            row["wall_time"] = wall
            rows.append(row)
        if policy is not None:
            res = guided_run(graph, src, policy, g=g)
            row = res.summary()
            row["wall_time"] = res.total_time
            rows.append(row)

    import pandas as pd

    df = pd.DataFrame(rows)
    df["graph_id"] = key
    stats_rows: list[dict] = []
    if policy is not None and "algorithm" in df:
        proposed = f"mlbf_{policy.name}"
        baselines = [a for a in algo_names if a in BASELINES]
        stats = paired_comparison(df, "attempts", proposed, baselines, seed=seed)
        stats_rows = stats.to_dict("records") if not stats.empty else []

    return {
        "scenario": scenario_summary(graph, spec, key),
        "rows": rows,
        "stats_attempts": stats_rows,
        "disclaimer": DISCLAIMER,
    }


# --- policy comparison (objective 3: RF vs LR vs offline oracle) ----------------------------------


def policy_compare(
    spec: dict[str, Any], model_tag: str | None, n_sources: int, g: int, seed: int = 0
) -> dict[str, Any]:
    """Compare relaxation work of the LR and RF policies against the offline oracle and Standard BF.

    The oracle relaxes edges in the perfect (offline-derived) order, so its work is the *lower bound* any
    ordering policy could achieve; Standard BF (full |V|-1 passes) is the upper bound. A policy's
    "oracle regret" is the fraction of the oracle->standard work gap it still leaves on the table
    (0 = matches the oracle, 1 = no better than Standard BF). This isolates "ordering cannot help here"
    (oracle ~ standard) from "the policy under-performed" (policy >> oracle).
    """
    import numpy as np

    from app.core.bellman_ford import standard_bf
    from app.core.oracle import oracle
    from app.ml.inference import guided_run

    graph, key = build_graph(spec)
    sources = stratified_sources(graph, n_sources, seed=seed)
    lr_policy, _warn_lr = safe_policy(model_tag, "lr")
    rf_policy, warn = safe_policy(model_tag, "rf")

    work: dict[str, list[int]] = {"standard_bf": [], "oracle": [], "mlbf_lr": [], "mlbf_rf": []}
    for src in sources:
        work["standard_bf"].append(standard_bf(graph, src).attempts)
        work["oracle"].append(oracle(graph, src).attempts)
        if lr_policy is not None:
            work["mlbf_lr"].append(guided_run(graph, src, lr_policy, g=g).attempts)
        if rf_policy is not None:
            work["mlbf_rf"].append(guided_run(graph, src, rf_policy, g=g).attempts)

    med = {k: float(np.median(v)) for k, v in work.items() if v}
    std = med.get("standard_bf", 0.0)
    orc = med.get("oracle", 0.0)
    span = std - orc

    def regret(name: str) -> float | None:
        v = med.get(name)
        if v is None or span <= 0:
            return None
        return max(0.0, min(1.0, (v - orc) / span))

    return {
        "scenario_id": key,
        "attempts": med,
        "regret": {"mlbf_lr": regret("mlbf_lr"), "mlbf_rf": regret("mlbf_rf")},
        "n_sources": len(sources),
        "model_warning": warn,
        "disclaimer": DISCLAIMER,
    }


# --- exactness & safety (objective 4: policy can only reorder, never corrupt) ---------------------


def exactness_report(
    spec: dict[str, Any], model_tag: str | None, n_sources: int, g: int, seed: int = 0
) -> dict[str, Any]:
    """Prove the safety claim empirically: the guided method returns Standard-BF-identical distances and
    the same negative-cycle verdict for *any* policy — the trained RF/LR policies and a deliberately
    adversarial (random and reverse) policy. A bad policy can only do more relaxation work (be slower),
    never change the answer.
    """
    import numpy as np

    from app.core.bellman_ford import standard_bf
    from app.core.ml_guided_bellman_ford import ml_guided_bellman_ford
    from app.core.policy import AdversarialPolicy
    from app.ml.inference import guided_run

    graph, key = build_graph(spec)
    sources = stratified_sources(graph, n_sources, seed=seed)
    rf_policy, warn = safe_policy(model_tag, "rf")
    lr_policy, _warn_lr = safe_policy(model_tag, "lr")

    runners: list[tuple[str, Any]] = []
    if rf_policy is not None:
        runners.append(("RF policy", lambda s: guided_run(graph, s, rf_policy, g=g)))
    if lr_policy is not None:
        runners.append(("LR policy", lambda s: guided_run(graph, s, lr_policy, g=g)))
    runners.append(("Adversarial (random)",
                    lambda s: ml_guided_bellman_ford(graph, s, AdversarialPolicy(graph.m, seed=seed), g=g, feature_provider=None)))
    runners.append(("Adversarial (reverse)",
                    lambda s: ml_guided_bellman_ford(graph, s, AdversarialPolicy(graph.m, mode="reverse"), g=g, feature_provider=None)))

    max_diff = {label: 0.0 for label, _ in runners}
    cycle_agree = {label: True for label, _ in runners}
    exact = {label: True for label, _ in runners}
    attempts = {label: [] for label, _ in runners}
    ref_attempts: list[int] = []
    any_cycle = False

    for s in sources:
        ref = standard_bf(graph, s)
        ref_attempts.append(ref.attempts)
        any_cycle = any_cycle or ref.negative_cycle
        ref_finite = np.isfinite(ref.dist)
        for label, run in runners:
            res = run(s)
            attempts[label].append(res.attempts)
            if res.negative_cycle != ref.negative_cycle:
                cycle_agree[label] = False
            if not ref.negative_cycle:
                diff = np.abs(res.dist[ref_finite] - ref.dist[ref_finite])
                d = float(diff.max()) if diff.size else 0.0
                same_inf = bool(np.array_equal(np.isfinite(res.dist), ref_finite))
                max_diff[label] = max(max_diff[label], d)
                if d > 1e-9 or not same_inf:
                    exact[label] = False

    rows = [
        {
            "policy": label,
            "exact": bool(exact[label] and cycle_agree[label]),
            "max_dist_diff": max_diff[label],
            "cycle_agreement": bool(cycle_agree[label]),
            "median_attempts": float(np.median(attempts[label])) if attempts[label] else 0.0,
        }
        for label, _ in runners
    ]
    return {
        "scenario_id": key,
        "n_sources": len(sources),
        "any_cycle": bool(any_cycle),
        "standard_attempts": float(np.median(ref_attempts)) if ref_attempts else 0.0,
        "all_exact": all(r["exact"] for r in rows),
        "rows": rows,
        "model_warning": warn,
        "disclaimer": DISCLAIMER,
    }


# --- cycle forensics ------------------------------------------------------------------------------


def cycle_report(spec: dict[str, Any], source: int | None) -> dict[str, Any]:
    graph, _ = build_graph(spec)
    rep = find_negative_cycle(graph, source=source)
    if rep is None:
        return {"has_cycle": False}
    proj = _airspace_projector(spec)
    loop: list[dict] = []
    for v in rep.vertices:
        node: dict[str, Any] = {"id": int(v)}
        if proj:
            node["x"], node["y"] = proj(int(v))
        loop.append(node)
    return {
        "has_cycle": True,
        "vertices": rep.vertices,
        "total_cost": rep.total_cost,
        "dominant_term": rep.dominant_term,
        "reachable_from_source": rep.reachable_from_source,
        "loop": loop,
    }


# --- race trace -----------------------------------------------------------------------------------


def race_traces(spec: dict[str, Any], source: int, model_tag: str | None, which: str, g: int) -> list[dict]:
    """Standard-BF and guided traces (real per-pass state) for the side-by-side animation."""
    graph, _ = build_graph(spec)
    traces: list[RaceTrace] = [trace_standard_bf(graph, source)]
    policy, _warn = safe_policy(model_tag, which)
    if policy is not None:
        provider = FeatureProvider(graph)
        traces.append(trace_guided(graph, source, policy, g=g, feature_provider=provider))
    return [t.to_dict() for t in traces]


# --- graph visualisation --------------------------------------------------------------------------


def _layout(graph: Graph, source: int, spec: dict[str, Any], max_nodes: int):
    """Shared map layout: pick the nodes nearest the source, project them, classify edges.

    Returns ``(keep, coords, nodes, edges, rep, res)`` reused by both the static map and the animated
    propagation view, so they always render the same node set and geometry.
    """
    import numpy as np

    from app.core.bellman_ford import standard_bf

    res = standard_bf(graph, source)
    finite = np.where(np.isfinite(res.dist))[0]
    order = finite[np.argsort(res.dist[finite])][:max_nodes] if finite.size > max_nodes else finite
    keep = {int(i) for i in order}
    keep.add(source)

    rep = find_negative_cycle(graph, source=source)
    cycle_nodes = set(rep.vertices) if rep else set()
    cycle_edges = {(int(graph.tail[e]), int(graph.head[e])) for e in (rep.edges if rep else [])}

    coords: dict[int, tuple[float, float]] = {}
    if spec.get("kind") == "airspace":
        from app.graph.state_expanded import AirspaceSpec, build_state_expanded

        ag = build_state_expanded(AirspaceSpec(
            region=spec["region"], grid=spec["grid"], alt_layers=spec["alt_layers"],
            time_buckets=spec["time_buckets"], battery_buckets=spec["battery_buckets"],
            seed=spec["seed"], inject_inconsistency=spec.get("inject_inconsistency", False),
        ))
        tb = spec["time_buckets"] * spec["battery_buckets"]
        for i in keep:
            cell = i // tb
            ix, iy, layer = ag.cell_xyz[cell]
            coords[i] = (float(ix) + 0.12 * float(layer), float(iy) + 0.12 * float(layer))

    nodes = []
    for i in sorted(keep):
        node = {"id": str(i), "is_source": i == source, "is_cycle": i in cycle_nodes}
        if i in coords:
            node["x"], node["y"] = coords[i]
        nodes.append(node)

    edges = []
    for e in range(graph.m):
        u, v = int(graph.tail[e]), int(graph.head[e])
        if u not in keep or v not in keep:
            continue
        if (u, v) in cycle_edges:
            cat = "cycle"
        elif res.pred[v] == u:
            cat = "route"
        elif graph.weight[e] < 0:
            cat = "negative"
        else:
            cat = "positive"
        edges.append({"source": str(u), "target": str(v), "category": cat,
                      "weight": round(float(graph.weight[e]), 3)})
        if len(edges) > 5 * max_nodes:
            break
    return keep, coords, nodes, edges, rep, res


def graph_viz(spec: dict[str, Any], source: int, max_nodes: int = 220) -> dict[str, Any]:
    """Capped node/edge payload for the static route-map view."""
    graph, key = build_graph(spec)
    keep, coords, nodes, edges, rep, _ = _layout(graph, source, spec, max_nodes)
    return {
        "scenario_id": key,
        "kind": spec.get("kind"),
        "source": source,
        "n_shown": len(nodes),
        "has_layout": bool(coords),
        "negative_cycle": rep is not None,
        "nodes": nodes,
        "edges": edges,
    }


def propagation(
    spec: dict[str, Any],
    source: int,
    algorithms: list[str],
    model_tag: str | None,
    g: int,
    max_nodes: int = 220,
) -> dict[str, Any]:
    """Per-pass propagation traces for several algorithms over one shared map layout.

    Returns the common node/edge layout plus, for each requested algorithm, the sequence of frames
    (which vertices improved each pass, cumulative attempts, fraction reached) so the dashboard can
    animate how each algorithm discovers the shortest-path tree across the real terrain and compare
    their convergence speed honestly.
    """
    from app.core.race import PASS_BASED, trace_algorithm
    from app.ml.features import FeatureProvider

    graph, key = build_graph(spec)
    keep, _coords, nodes, edges, rep, _ = _layout(graph, source, spec, max_nodes)

    policy, _warn = safe_policy(model_tag, "rf")

    traces: dict[str, Any] = {}
    for algo in algorithms:
        if algo == "mlbf" and policy is None:
            continue
        base = "mlbf" if algo.startswith("mlbf") else algo
        if base not in PASS_BASED:
            continue
        provider = FeatureProvider(graph) if base == "mlbf" else None
        trace = trace_algorithm(graph, source, base, policy=policy, g=g, feature_provider=provider)
        # Keep only frames' changed nodes that are in the rendered set.
        frames = []
        for f in trace.frames:
            changed = [c for c in f.changed_nodes if c in keep]
            frames.append({
                "pass_index": f.pass_index, "phase": f.phase, "relaxed": f.relaxed,
                "attempts": f.attempts, "frac_reached": f.frac_reached, "changed_nodes": changed,
            })
        traces[trace.algorithm] = {
            "frames": frames,
            "total_attempts": trace.total_attempts,
            "passes": trace.passes,
            "negative_cycle": trace.negative_cycle,
        }

    return {
        "scenario_id": key,
        "kind": spec.get("kind"),
        "source": source,
        "n_shown": len(nodes),
        "has_layout": any("x" in n for n in nodes),
        "negative_cycle": rep is not None,
        "nodes": nodes,
        "edges": edges,
        "algorithms": traces,
    }


# --- point-to-point route planner -----------------------------------------------------------------


def _airspace_projector(spec: dict[str, Any]):
    """Return a function node_id -> (x, y) grid coords for airspace specs, else ``None``."""
    if spec.get("kind") != "airspace":
        return None
    from app.graph.state_expanded import AirspaceSpec, build_state_expanded

    ag = build_state_expanded(AirspaceSpec(
        region=spec["region"], grid=spec["grid"], alt_layers=spec["alt_layers"],
        time_buckets=spec["time_buckets"], battery_buckets=spec["battery_buckets"],
        seed=spec["seed"], inject_inconsistency=spec.get("inject_inconsistency", False),
    ))
    tb = spec["time_buckets"] * spec["battery_buckets"]
    cell_xyz = ag.cell_xyz

    def f(i: int) -> tuple[float, float]:
        cell = i // tb
        ix, iy, layer = cell_xyz[cell]
        return (float(ix) + 0.12 * float(layer), float(iy) + 0.12 * float(layer))

    return f


def _decompose(node: int, spec: dict[str, Any]) -> dict[str, int]:
    """Recover (ix, iy, alt, tau, battery) from a state-expanded airspace node id."""
    t, b, al, gy = spec["time_buckets"], spec["battery_buckets"], spec["alt_layers"], spec["grid"]
    tb = t * b
    cell, rem = node // tb, node % tb
    tau, beta = rem // b, rem % b
    ia = cell % al
    cellxy = cell // al
    iy = cellxy % gy
    ix = cellxy // gy
    return {"ix": int(ix), "iy": int(iy), "alt": int(ia), "tau": int(tau), "battery": int(beta)}


def _path_segments(graph: Graph, path_ids: list[int]) -> list[dict]:
    """Per-edge cost-term breakdown along the path (energy legibility for the flight profile)."""
    from app.graph.graph import COST_TERMS

    if len(path_ids) < 2:
        return []
    # (u,v) -> the (cheapest) edge index, so we read the term breakdown the shortest path actually used.
    lookup: dict[tuple[int, int], int] = {}
    for e in range(graph.m):
        key = (int(graph.tail[e]), int(graph.head[e]))
        if key not in lookup or graph.weight[e] < graph.weight[lookup[key]]:
            lookup[key] = e
    segs: list[dict] = []
    for u, v in zip(path_ids[:-1], path_ids[1:], strict=False):
        e = lookup.get((u, v))
        if e is None:
            continue
        seg = {"from": int(u), "to": int(v), "weight": round(float(graph.weight[e]), 3)}
        if graph.cost_terms is not None:
            seg["terms"] = {name: round(float(graph.cost_terms[e, i]), 3) for i, name in enumerate(COST_TERMS)}
        segs.append(seg)
    return segs


def _reconstruct_path(pred, source: int, target: int) -> list[int]:
    """Walk predecessors from target back to source; returns [] if the chain breaks."""
    path = [target]
    cur = target
    for _ in range(len(pred) + 1):
        if cur == source:
            path.reverse()
            return path
        nxt = int(pred[cur])
        if nxt < 0:
            return []
        path.append(nxt)
        cur = nxt
    return []


def _select_clinics(graph: Graph, ref, spec: dict[str, Any], proj, n_clinics: int = 20) -> list[dict]:
    """Candidate destination 'clinics': distinct GROUND cells spread across the near->far range."""
    import numpy as np

    finite = np.where(np.isfinite(ref.dist) & (np.arange(graph.n) != ref.source))[0]
    is_airspace = spec.get("kind") == "airspace"
    tb = (spec["time_buckets"] * spec["battery_buckets"]) if is_airspace else 1
    alt = spec["alt_layers"] if is_airspace else 1

    order_asc = finite[np.argsort(ref.dist[finite])]  # near -> far
    seen_ground: set[int] = set()
    distinct: list[int] = []
    for i in order_asc:
        i = int(i)
        ground = (i // tb) // alt  # collapse altitude so one clinic per map location
        if ground in seen_ground:
            continue
        seen_ground.add(ground)
        distinct.append(i)
    if len(distinct) <= n_clinics:
        chosen = distinct
    else:
        step = len(distinct) / n_clinics
        chosen = [distinct[int(k * step)] for k in range(n_clinics)]
    clinics: list[dict] = []
    for i in chosen:
        c = {"id": i, "label": f"Clinic {len(clinics) + 1}", "dist": round(float(ref.dist[i]), 2)}
        if proj:
            c["x"], c["y"] = proj(i)
        clinics.append(c)
    return clinics


def route(
    spec: dict[str, Any],
    source: int,
    target: int | None,
    algorithms: list[str],
    model_tag: str | None,
    g: int,
    repeats: int = 5,
) -> dict[str, Any]:
    """Plan a single source->target route and compare how each algorithm computes that exact answer.

    The route itself is identical for every algorithm (exactness guarantee); what differs is the work
    and latency to reach it. Returns the canonical path (node ids + projected coords), the per-algorithm
    comparison rows (latency, relaxation attempts, route cost, negative-cycle verdict), the candidate
    destination "clinics", and — if a model tag is given — that policy's prediction-accuracy metrics.
    """
    import time

    import numpy as np

    from app.core.algorithms import BASELINES, run_baseline
    from app.core.bellman_ford import standard_bf
    from app.ml.inference import guided_run

    graph, key = build_graph(spec)
    _t0 = time.perf_counter()
    ref = standard_bf(graph, source)
    ref_latency = time.perf_counter() - _t0

    # Candidate destinations spread across the near->far range (one per ground cell).
    proj = _airspace_projector(spec)
    is_airspace = spec.get("kind") == "airspace"
    clinics = _select_clinics(graph, ref, spec, proj)

    if target is None:
        target = clinics[0]["id"] if clinics else source

    reachable = bool(np.isfinite(ref.dist[target]))
    defined = not ref.negative_cycle
    path_ids = _reconstruct_path(ref.pred, source, target) if (reachable and defined) else []
    is_airspace = spec.get("kind") == "airspace"
    path = []
    for i in path_ids:
        node: dict[str, Any] = {"id": i}
        if proj:
            node["x"], node["y"] = proj(i)
        if is_airspace:
            node.update(_decompose(i, spec))
        path.append(node)
    segments = _path_segments(graph, path_ids)

    # The amortisation point: one source computation yields the optimal path to EVERY clinic. Return
    # them all so the dashboard can fan out simultaneous routes from the single hub query.
    clinic_paths: list[dict] = []
    if reachable and defined:
        for c in clinics:
            cp_ids = _reconstruct_path(ref.pred, source, int(c["id"]))
            cp_nodes = []
            for i in cp_ids:
                cn: dict[str, Any] = {"id": i}
                if proj:
                    cn["x"], cn["y"] = proj(i)
                if is_airspace:
                    cn.update(_decompose(i, spec))
                cp_nodes.append(cn)
            clinic_paths.append({"clinic": int(c["id"]), "label": c["label"], "path": cp_nodes})

    # Per-algorithm timing on the same query. Large graphs (and the undefined/negative-cycle case where
    # every algorithm must grind the full |V|-1 bound) are bounded so the request stays responsive:
    # one timed run instead of several, no separate warm-up (Numba kernels are disk-cached), and the
    # redundant static-order/Johnson baselines are dropped when the route is undefined (they all do
    # identical work then). The canonical standard-BF run is reused rather than repeated.
    big = graph.n > 2500
    repeats_eff = 1 if big else repeats
    algo_names = [a for a in algorithms if a in BASELINES or a == "mlbf"]
    if not defined:
        # With a reachable negative cycle every algorithm grinds the full |V|-1 bound, so the extra
        # baselines add no insight. Keep only the methods the dashboard shows plus the learned policy.
        keep = {"standard_bf", "johnson_dijkstra", "mlbf"}
        algo_names = [a for a in algo_names if a in keep]

    policy, model_warning = safe_policy(model_tag, "rf")
    if policy is None:
        algo_names = [a for a in algo_names if a != "mlbf"]

    def run_once(name: str):
        if name == "mlbf" and policy is not None:
            return guided_run(graph, source, policy, g=g)
        return run_baseline(name, graph, source)

    rows: list[dict] = []
    for name in algo_names:
        if name == "mlbf" and policy is None:
            continue
        if name == "standard_bf":
            res, latency = ref, ref_latency  # reuse the canonical run (already an exact standard BF)
        else:
            if not big:
                run_once(name)  # warm-up only when it is cheap to do so
            times = []
            res = None
            for _ in range(max(repeats_eff, 1)):
                t0 = time.perf_counter()
                res = run_once(name)
                times.append(time.perf_counter() - t0)
            latency = float(np.median(times))
        assert res is not None
        cost = float(res.dist[target]) if np.isfinite(res.dist[target]) else None
        rows.append({
            "algorithm": res.algorithm,
            "latency_ms": round(latency * 1e3, 3),
            "attempts": res.attempts,
            "passes": res.passes,
            "route_cost": None if cost is None else round(cost, 3),
            "negative_cycle": res.negative_cycle,
        })

    # Policy accuracy (from the trained model's stored metrics), only if the model actually loaded.
    policy_metrics = None
    if policy is not None:
        try:
            from app.ml.registry import load_meta
            policy_metrics = load_meta(model_tag).get("metrics", {})
        except Exception:
            policy_metrics = None

    return {
        "scenario_id": key,
        "kind": spec.get("kind"),
        "source": source,
        "source_xy": list(proj(source)) if proj else None,
        "target": target,
        "reachable": reachable,
        "defined": defined,
        "route_cost": None if not (reachable and defined) else round(float(ref.dist[target]), 3),
        "hops": max(len(path_ids) - 1, 0),
        "path": path,
        "segments": segments,
        "clinic_paths": clinic_paths,
        "clinics": clinics,
        "rows": rows,
        "policy_metrics": policy_metrics,
        "model_warning": model_warning,
        "disclaimer": DISCLAIMER,
    }


# --- interactive method runner (the Live Demo "fly a method" experience) --------------------------


# Methods the interactive runner can fly. "ml" is the proposed guided method; "naive_dijkstra" is the
# teaching baseline that is wrong on negative edges (it has no correct, deployable role elsewhere).
METHOD_LABELS: dict[str, str] = {
    "ml": "ML-guided (ours)",
    "standard_bf": "Standard Bellman-Ford",
    "johnson_dijkstra": "Johnson + Dijkstra",
    "naive_dijkstra": "Naive Dijkstra",
}


def method_run(
    spec: dict[str, Any], source: int, target: int | None, method: str, model_tag: str | None,
    g: int, repeats: int = 3,
) -> dict[str, Any]:
    """Run ONE method from source->target and return everything the demo needs to fly it convincingly.

    Includes the method's own path (which, for Naive Dijkstra, may be wrong), the exact reference path,
    live-countable work metrics (relaxation attempts, passes, measured latency), the per-leg energy
    breakdown, the candidate clinics, all negative edges and any reachable negative cycle for the map,
    and — crucially — a correctness audit: the vertices where the method's distance disagrees with the
    exact Standard-BF answer (this is how Naive Dijkstra's failure is shown on the terrain).
    """
    import time

    import numpy as np

    from app.core.algorithms import run_baseline
    from app.core.bellman_ford import standard_bf
    from app.core.dijkstra import naive_dijkstra
    from app.ml.inference import guided_run

    graph, key = build_graph(spec)
    proj = _airspace_projector(spec)
    is_airspace = spec.get("kind") == "airspace"

    ref = standard_bf(graph, source)  # exact correctness reference
    clinics = _select_clinics(graph, ref, spec, proj)

    policy, model_warning = safe_policy(model_tag, "rf")
    if method == "ml" and policy is None:
        method = "standard_bf"  # graceful fallback when no model is available
        model_warning = model_warning or "no model available; flew Standard BF instead"

    def run_once():
        if method == "ml":
            return guided_run(graph, source, policy, g=g)
        if method == "naive_dijkstra":
            return naive_dijkstra(graph, source)
        if method == "standard_bf":
            return standard_bf(graph, source)
        return run_baseline(method, graph, source)

    big = graph.n > 2500
    reps = 1 if big else max(repeats, 1)
    if not big:
        run_once()  # warm-up (Numba/JIT) when cheap
    times: list[float] = []
    res = None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = run_once()
        times.append(time.perf_counter() - t0)
    assert res is not None
    latency = float(np.median(times))

    def nodes_of(path_ids: list[int]) -> list[dict]:
        out: list[dict] = []
        for i in path_ids:
            node: dict[str, Any] = {"id": int(i)}
            if proj:
                node["x"], node["y"] = proj(int(i))
            if is_airspace:
                node.update(_decompose(int(i), spec))
            out.append(node)
        return out

    # Correctness audit: where does this method's distance disagree with the exact answer?
    finite_ref = np.isfinite(ref.dist)
    diff = np.where(finite_ref, np.abs(res.dist - ref.dist), 0.0)
    wrong_mask = finite_ref & ((diff > 1e-6) | ~np.isfinite(res.dist))
    wrong_ids = np.where(wrong_mask)[0]
    wrong_set = {int(i) for i in wrong_ids}
    wrong_nodes: list[dict] = []
    for i in wrong_ids[:200]:
        i = int(i)
        node = {
            "id": i,
            "method_dist": None if not np.isfinite(res.dist[i]) else round(float(res.dist[i]), 3),
            "exact_dist": round(float(ref.dist[i]), 3),
        }
        if proj:
            node["x"], node["y"] = proj(i)
        wrong_nodes.append(node)

    # Default destination = farthest clinic. For Naive Dijkstra, prefer the farthest clinic where it is
    # actually WRONG, so the auto demo shows a real route-level failure rather than a lucky match.
    if target is None:
        chosen = clinics[-1]["id"] if clinics else source
        if method == "naive_dijkstra" and wrong_set:
            wrong_clinics = [c["id"] for c in clinics if c["id"] in wrong_set]
            if wrong_clinics:
                chosen = wrong_clinics[-1]
        target = chosen

    # The method's own path (from its predecessors) and the exact reference path.
    method_path_ids = _reconstruct_path(res.pred, source, target)
    exact_path_ids = _reconstruct_path(ref.pred, source, target) if not ref.negative_cycle else []

    method_cost = float(res.dist[target]) if np.isfinite(res.dist[target]) else None
    exact_cost = float(ref.dist[target]) if np.isfinite(ref.dist[target]) else None
    # "correct" = the method matched the exact answer EVERYWHERE (the real correctness claim).
    exact_everywhere = bool(
        ref.negative_cycle == res.negative_cycle and (ref.negative_cycle or wrong_ids.size == 0)
    )
    # Whether the flown route to THIS destination happens to match (may be true even when not exact
    # everywhere — Dijkstra can be lucky at some targets).
    target_cost_matches = bool(
        ref.negative_cycle == res.negative_cycle
        and (ref.negative_cycle or (method_cost is not None and exact_cost is not None
                                    and abs(method_cost - exact_cost) <= 1e-6))
    )

    # Map overlays: all negative edges + any reachable negative cycle.
    neg_edges: list[dict] = []
    if proj is not None:
        negmask = graph.weight < 0
        idx = np.where(negmask)[0]
        for e in idx[:600]:
            e = int(e)
            ux, uy = proj(int(graph.tail[e]))
            vx, vy = proj(int(graph.head[e]))
            neg_edges.append({"x1": ux, "y1": uy, "x2": vx, "y2": vy})
    cyc = cycle_report(spec, source)

    return {
        "scenario_id": key,
        "kind": spec.get("kind"),
        "method": method,
        "method_label": METHOD_LABELS.get(method, method),
        "source": source,
        "source_xy": list(proj(source)) if proj else None,
        "target": int(target),
        "clinics": clinics,
        "path": nodes_of(method_path_ids),          # the method's path (possibly wrong)
        "exact_path": nodes_of(exact_path_ids),     # the true shortest path
        "segments": _path_segments(graph, method_path_ids),
        "row": {
            "method": method,
            "label": METHOD_LABELS.get(method, method),
            "latency_ms": round(latency * 1e3, 3),
            "attempts": int(res.attempts),
            "passes": int(res.passes),
            "route_cost": None if method_cost is None else round(method_cost, 3),
            "exact_cost": None if exact_cost is None else round(exact_cost, 3),
            "negative_cycle": bool(res.negative_cycle),
            "correct": exact_everywhere,
            "target_cost_matches": target_cost_matches,
            "n_wrong": int(wrong_ids.size),
            "hops": max(len(method_path_ids) - 1, 0),
            # Where the wall-clock goes (ms): ML "overhead" = static feature extraction + inference;
            # "work" = the guided/convergence/verification relaxation phases. Shows honestly that the
            # ML method's wall-time is dominated by inference, not by the (few) relaxations it performs.
            "phases": {k: round(v * 1e3, 3) for k, v in res.phase_times.items()},
            "overhead_ms": round(res.guidance_overhead * 1e3, 3),
        },
        "wrong_nodes": wrong_nodes,
        "neg_edges": neg_edges,
        "cycle": cyc,
        "reachable": bool(np.isfinite(ref.dist[target])),
        "defined": not ref.negative_cycle,
        "model_warning": model_warning,
        "disclaimer": DISCLAIMER,
    }


# --- meta -----------------------------------------------------------------------------------------


def meta() -> dict[str, Any]:
    from app.graph.state_expanded import REGION_PROFILES

    return {
        "algorithms": [*BASELINES.keys(), "oracle", "mlbf_lr", "mlbf_rf"],
        "regions": list(REGION_PROFILES.keys()),
        "sweeps": ["small", "scaling", "density", "negfrac"],
        "disclaimer": DISCLAIMER,
        "auth_enabled": get_settings().auth_enabled,
    }
