"""RQ worker entry point and a dispatch helper with a synchronous fallback.

In the Docker stack a dedicated ``worker`` service runs :func:`main` and consumes the queue. For native
development without Redis, :func:`dispatch` detects that no queue is reachable and simply runs the job in
process, so every endpoint works with zero services — the long-run-on-a-worker path is wired but optional.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from app.config import get_settings
from app.logging import configure_logging

log = logging.getLogger("safeair.worker")
QUEUE_NAME = "safeair"


def _get_queue():
    """Return an RQ Queue if Redis is reachable, else ``None``."""
    try:
        from redis import Redis
        from rq import Queue

        conn = Redis.from_url(get_settings().redis_url, socket_connect_timeout=0.5)
        conn.ping()
        return Queue(QUEUE_NAME, connection=conn)
    except Exception:
        return None


def dispatch(func: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Enqueue ``func`` on the worker if available, else run it inline.

    Returns ``{"mode": "queued"|"inline", "job_id": ..., "result": ...}``. Inline runs include the
    result directly; queued runs return the RQ job id for polling.
    """
    queue = _get_queue()
    if queue is None:
        result = func(*args, **kwargs)
        return {"mode": "inline", "job_id": None, "result": result}
    job = queue.enqueue(func, *args, **kwargs)
    return {"mode": "queued", "job_id": job.id, "result": None}


def main() -> None:  # pragma: no cover - exercised in the Docker worker
    """Run the RQ worker, blocking on the queue."""
    configure_logging()
    from redis import Redis
    from rq import Queue, Worker

    conn = Redis.from_url(get_settings().redis_url)
    log.info("worker starting", extra={"extra": {"queue": QUEUE_NAME}})
    Worker([Queue(QUEUE_NAME, connection=conn)], connection=conn).work(with_scheduler=True)


if __name__ == "__main__":  # pragma: no cover
    main()
