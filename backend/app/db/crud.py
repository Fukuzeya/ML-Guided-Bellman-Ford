"""Thin CRUD helpers over the ORM, used by routers and the worker."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import BenchmarkJob, ModelRecord, Run, Scenario


def upsert_scenario(session: Session, scenario_id: str, kind: str, params: dict, name: str = "") -> Scenario:
    """Return the existing scenario row for ``scenario_id`` or create it."""
    existing = session.scalar(select(Scenario).where(Scenario.scenario_id == scenario_id))
    if existing:
        return existing
    row = Scenario(scenario_id=scenario_id, kind=kind, params=params, name=name)
    session.add(row)
    session.flush()
    return row


def add_runs(session: Session, scenario_pk: int, rows: list[dict[str, Any]]) -> int:
    """Persist benchmark run rows; returns the count written."""
    for r in rows:
        session.add(Run(
            scenario_pk=scenario_pk,
            algorithm=r.get("algorithm", "?"),
            source=int(r.get("source", 0)),
            attempts=int(r.get("attempts", 0)),
            passes=int(r.get("passes", 0)),
            negative_cycle=bool(r.get("negative_cycle", False)),
            total_time=float(r.get("total_time", r.get("wall_time", 0.0))),
            metrics=r,
        ))
    return len(rows)


def list_scenarios(session: Session, limit: int = 100) -> list[Scenario]:
    return list(session.scalars(select(Scenario).order_by(Scenario.created.desc()).limit(limit)))


def record_model(session: Session, tag: str, metrics: dict) -> ModelRecord:
    row = ModelRecord(tag=tag, metrics=metrics)
    session.add(row)
    session.flush()
    return row


def list_models(session: Session, limit: int = 100) -> list[ModelRecord]:
    """Most-recent record per tag (training re-inserts rows, so de-duplicate by tag)."""
    rows = session.scalars(select(ModelRecord).order_by(ModelRecord.created.desc()))
    seen: set[str] = set()
    out: list[ModelRecord] = []
    for r in rows:
        if r.tag in seen:
            continue
        seen.add(r.tag)
        out.append(r)
        if len(out) >= limit:
            break
    return out


def create_job(session: Session, sweep: str, seed: int) -> BenchmarkJob:
    job = BenchmarkJob(sweep=sweep, seed=seed, status="queued")
    session.add(job)
    session.flush()
    return job


def update_job(session: Session, job_id: int, status: str, summary: dict | None = None) -> None:
    job = session.get(BenchmarkJob, job_id)
    if job:
        job.status = status
        if summary is not None:
            job.summary = summary
