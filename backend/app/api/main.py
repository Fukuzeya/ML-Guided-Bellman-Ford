"""FastAPI application factory.

Wires structured logging, permissive CORS for the Angular dev server, the REST + WebSocket routes, and
schema bootstrap on startup. Auto-generated OpenAPI docs live at ``/docs``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import DISCLAIMER
from app.db.session import init_db
from app.logging import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="SafeAir-ZW",
        version="0.1.0",
        description="Decision-support SIMULATION for Safe ML-Guided Bellman-Ford drone routing. "
                    + DISCLAIMER,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:4200", "http://127.0.0.1:4200"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
