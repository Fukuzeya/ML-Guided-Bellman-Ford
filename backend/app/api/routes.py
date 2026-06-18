"""REST + WebSocket routes.

Thin handlers that validate input (Pydantic schemas), delegate to the service layer, and persist where
useful. The WebSocket streams the real per-pass race frames so the dashboard animates genuine algorithm
state. Every state-changing route depends on :func:`require_auth` (a no-op unless auth is enabled).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.api import service
from app.api.auth import require_auth
from app.api.schemas import (
    BenchmarkIn,
    BenchmarkOut,
    CharacteriseIn,
    CycleIn,
    CycleOut,
    ExactnessIn,
    GraphVizIn,
    MethodRunIn,
    PolicyCompareIn,
    PropagationIn,
    RaceIn,
    RouteIn,
    ScenarioOut,
    TrainIn,
)
from app.db import crud
from app.db.session import get_session
from app.graph.negcycle_characterise import characterise

log = logging.getLogger("safeair.api")
router = APIRouter()


@router.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}


@router.get("/api/meta", tags=["meta"])
def get_meta() -> dict:
    return service.meta()


@router.post("/api/scenarios", response_model=ScenarioOut, tags=["scenarios"],
             dependencies=[Depends(require_auth)])
def create_scenario(body: BenchmarkIn, session: Session = Depends(get_session)) -> ScenarioOut:
    spec = body.spec.model_dump()
    graph, key = service.build_graph(spec)
    crud.upsert_scenario(session, key, spec.get("kind", "?"), spec)
    session.commit()
    return ScenarioOut(**service.scenario_summary(graph, spec, key))


@router.get("/api/scenarios", tags=["scenarios"])
def list_scenarios(session: Session = Depends(get_session)) -> list[dict]:
    return [{"scenario_id": s.scenario_id, "kind": s.kind, "params": s.params,
             "created": s.created.isoformat()} for s in crud.list_scenarios(session)]


@router.post("/api/benchmark", response_model=BenchmarkOut, tags=["runs"],
             dependencies=[Depends(require_auth)])
def run_benchmark(body: BenchmarkIn, session: Session = Depends(get_session)) -> BenchmarkOut:
    spec = body.spec.model_dump()
    try:
        result = service.run_benchmark(
            spec, body.sources, body.n_sources, body.algorithms, body.model_tag,
            body.g, body.repeats, seed=spec.get("seed", 0), which=body.which,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"model tag not found: {exc}") from exc
    # Persist scenario + runs. Persistence is best-effort: a storage error (e.g. a value that does not
    # fit a column) must never discard a successful computation, so we roll back and still return it.
    try:
        sc = crud.upsert_scenario(session, result["scenario"]["scenario_id"], spec.get("kind", "?"), spec)
        crud.add_runs(session, sc.id, result["rows"])
        session.commit()
    except Exception:
        session.rollback()
        log.exception("failed to persist benchmark runs; returning computed result anyway")
    return BenchmarkOut(**result)


@router.post("/api/cycle", response_model=CycleOut, tags=["forensics"])
def cycle(body: CycleIn) -> CycleOut:
    return CycleOut(**service.cycle_report(body.spec.model_dump(), body.source))


@router.post("/api/graph", tags=["map"])
def graph_viz(body: GraphVizIn) -> dict:
    return service.graph_viz(body.spec.model_dump(), body.source, body.max_nodes)


@router.post("/api/propagation", tags=["map"])
def propagation(body: PropagationIn) -> dict:
    return service.propagation(
        body.spec.model_dump(), body.source, body.algorithms, body.model_tag, body.g, body.max_nodes
    )


@router.post("/api/route", tags=["map"])
def route(body: RouteIn) -> dict:
    from app.core.algorithms import UI_BASELINES

    algorithms = body.algorithms or [*UI_BASELINES, *(["mlbf"] if body.model_tag else [])]
    return service.route(
        body.spec.model_dump(), body.source, body.target, algorithms, body.model_tag, body.g, body.repeats
    )


@router.post("/api/method-run", tags=["map"])
def method_run(body: MethodRunIn) -> dict:
    return service.method_run(
        body.spec.model_dump(), body.source, body.target, body.method, body.model_tag, body.g, body.repeats
    )


@router.post("/api/policy-compare", tags=["model"])
def policy_compare(body: PolicyCompareIn) -> dict:
    return service.policy_compare(body.spec.model_dump(), body.model_tag, body.n_sources, body.g)


@router.post("/api/exactness", tags=["model"])
def exactness(body: ExactnessIn) -> dict:
    return service.exactness_report(body.spec.model_dump(), body.model_tag, body.n_sources, body.g)


@router.post("/api/characterise", tags=["forensics"])
def characterise_region(body: CharacteriseIn) -> dict:
    return characterise(body.region, seed=body.seed, n_sources=body.n_sources)


@router.post("/api/train", tags=["models"], dependencies=[Depends(require_auth)])
def train(body: TrainIn) -> dict:
    """Train policies on a sweep (dispatched to the worker if Redis is up, else run inline)."""
    from app.tasks.jobs import train_job
    from app.tasks.worker import dispatch

    return dispatch(train_job, body.sweep, body.seed, body.g, body.rounds)


@router.get("/api/models", tags=["models"])
def list_models(session: Session = Depends(get_session)) -> list[dict]:
    # Only advertise models whose weights are actually on disk (registry rows can outlive their files
    # after a redeploy), so the UI never offers a model that would fail to load.
    from app.config import get_settings

    models_dir = get_settings().models_dir
    return [
        {"tag": m.tag, "metrics": m.metrics, "created": m.created.isoformat()}
        for m in crud.list_models(session)
        if (models_dir / f"{m.tag}_rf.joblib").exists()
    ]


@router.websocket("/ws/race")
async def ws_race(websocket: WebSocket) -> None:
    """Stream standard-BF and guided race traces frame by frame for the side-by-side animation.

    Client sends a :class:`RaceIn` JSON payload once; the server replies with a ``meta`` message, then
    interleaved ``frame`` messages (per algorithm, per pass), then a ``done`` message with final state.
    """
    await websocket.accept()
    try:
        payload = await websocket.receive_json()
        req = RaceIn.model_validate(payload)
        traces = service.race_traces(
            req.spec.model_dump(), req.source, req.model_tag, req.which, req.g
        )
        await websocket.send_json({
            "type": "meta",
            "algorithms": [t["algorithm"] for t in traces],
            "n_frames": [len(t["frames"]) for t in traces],
        })
        # Interleave frames so the client can animate the algorithms in lockstep.
        max_len = max((len(t["frames"]) for t in traces), default=0)
        for i in range(max_len):
            for t in traces:
                if i < len(t["frames"]):
                    await websocket.send_json({"type": "frame", "algorithm": t["algorithm"], **t["frames"][i]})
        await websocket.send_json({
            "type": "done",
            "results": [{"algorithm": t["algorithm"], "negative_cycle": t["negative_cycle"],
                         "total_attempts": t["total_attempts"], "passes": t["passes"]} for t in traces],
        })
    except WebSocketDisconnect:
        return
    except Exception as exc:  # surface validation/runtime errors to the client, then close
        await websocket.send_json({"type": "error", "detail": str(exc)})
    finally:
        await websocket.close()
