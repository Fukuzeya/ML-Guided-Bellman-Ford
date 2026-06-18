"""Engine / session management and schema bootstrap.

A single lazily-created engine keyed on the configured URL. SQLite gets ``check_same_thread=False`` so
FastAPI's threadpool can share it. ``init_db`` creates tables (Alembic owns migrations under Postgres at
P4+, but ``create_all`` keeps the SQLite dev path zero-config). ``session_scope`` is a transactional
context manager; ``get_session`` is the FastAPI dependency.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.models import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _engine, _SessionLocal
    if _engine is None:
        settings = get_settings()
        settings.ensure_dirs()
        url = settings.database_url
        kwargs: dict = {"future": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        _engine = create_engine(url, **kwargs)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def init_db() -> None:
    """Create all tables if absent."""
    get_engine()
    Base.metadata.create_all(bind=_engine)


def _session_factory() -> sessionmaker[Session]:
    if _SessionLocal is None:
        get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on error, always close."""
    session = _session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a session (commit handled by the caller/endpoint)."""
    session = _session_factory()()
    try:
        yield session
    finally:
        session.close()
