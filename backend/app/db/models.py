"""SQLAlchemy 2.0 ORM models.

Deliberately lean: flexible JSON payloads (``params``, ``metrics``, ``summary``) ride alongside a few
indexed scalar columns, so the experiment schema can evolve without migrations during prototyping while
still supporting the queries the dashboard needs. PostGIS airspace geometry is added at P8.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, BigInteger, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Scenario(Base):
    """A graph configuration (synthetic spec or airspace spec) the user can re-run."""

    __tablename__ = "scenarios"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scenario_id: Mapped[str] = mapped_column(String(32), index=True)  # content hash
    kind: Mapped[str] = mapped_column(String(64))
    name: Mapped[str] = mapped_column(String(128), default="")
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    runs: Mapped[list[Run]] = relationship(back_populates="scenario", cascade="all, delete-orphan")


class Run(Base):
    """One algorithm's result on one (scenario, source) — the paired benchmark unit."""

    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scenario_pk: Mapped[int] = mapped_column(ForeignKey("scenarios.id"), index=True)
    algorithm: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[int] = mapped_column(Integer)
    # Relaxation attempts can exceed 2^31 on large graphs (|V|-1 passes x |E|), so use a 64-bit column.
    attempts: Mapped[int] = mapped_column(BigInteger, default=0)
    passes: Mapped[int] = mapped_column(Integer, default=0)
    negative_cycle: Mapped[bool] = mapped_column(default=False)
    total_time: Mapped[float] = mapped_column(Float, default=0.0)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    scenario: Mapped[Scenario] = relationship(back_populates="runs")


class BenchmarkJob(Base):
    """A sweep/benchmark request and its lifecycle (queued -> running -> done/failed)."""

    __tablename__ = "benchmark_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sweep: Mapped[str] = mapped_column(String(64))
    seed: Mapped[int] = mapped_column(Integer, default=7)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    summary: Mapped[dict] = mapped_column(JSON, default=dict)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class ModelRecord(Base):
    """A registered trained-policy tag and its reported metrics (mirrors the joblib registry)."""

    __tablename__ = "model_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tag: Mapped[str] = mapped_column(String(64), index=True)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
