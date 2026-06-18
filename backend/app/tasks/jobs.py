"""Job functions executed by the RQ worker (or inline).

Each is a plain, importable function that manages its own DB session so it runs identically whether
dispatched to a worker process or called synchronously. Training is the canonical long job: it collects
on-policy data over a sweep, trains LR/RF, persists the models, and records metrics.
"""

from __future__ import annotations

from typing import Any

from app.experiments.splits import stratified_sources
from app.experiments.sweeps import SWEEPS
from app.graph.synthetic import make_graph
from app.ml.registry import save_policies
from app.ml.train import train_from_graphs


def train_job(sweep: str, seed: int = 7, g: int = 4, rounds: int = 2, train_sources: int = 4) -> dict[str, Any]:
    """Train policies on a sweep, persist them, and return the tag + metrics."""
    specs = SWEEPS[sweep](seed)
    pairs = []
    for spec in specs:
        graph = make_graph(spec)
        for s in stratified_sources(graph, train_sources, seed=seed):
            pairs.append((graph, s))
    trained = train_from_graphs(pairs, g=g, rounds=rounds, seed=seed)
    tag = f"{sweep}_{seed}"
    save_policies(trained, tag=tag, extra={"sweep": sweep})

    # Mirror metrics into the DB registry (best-effort; DB may be unconfigured in some contexts).
    try:
        from app.db.crud import record_model
        from app.db.session import init_db, session_scope

        init_db()
        with session_scope() as session:
            record_model(session, tag, trained.metrics)
    except Exception:  # pragma: no cover - persistence is non-fatal for the training result
        pass

    return {"tag": tag, "metrics": trained.metrics}
