"""API tests using FastAPI's TestClient against an isolated SQLite database.

Covers the REST contract (health, meta, scenarios, benchmark, cycle forensics) and the WebSocket race
streamer. A temporary DB and data dir keep these hermetic and parallel-safe.
"""

from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Point the app at an isolated SQLite file + data dir before the app/config singletons are built.
    monkeypatch.setenv("SAFEAIR_DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.setenv("SAFEAIR_DATA_DIR", str(tmp_path / "data"))
    # Reset cached singletons so the env vars take effect.
    import app.config as config
    import app.db.session as session

    config.get_settings.cache_clear()
    session._engine = None
    session._SessionLocal = None

    from app.api.main import create_app

    with TestClient(create_app()) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_meta_lists_algorithms_and_disclaimer(client):
    meta = client.get("/api/meta").json()
    assert "standard_bf" in meta["algorithms"]
    assert "mlbf_rf" in meta["algorithms"]
    assert "SIMULATION" in meta["disclaimer"]
    assert meta["auth_enabled"] is False


def test_create_scenario_and_benchmark(client):
    spec = {"spec": {"kind": "synthetic", "n": 60, "density": 0.07, "neg_fraction": 0.3, "seed": 1},
            "n_sources": 3}
    sc = client.post("/api/scenarios", json=spec).json()
    assert sc["n"] == 60 and sc["m"] > 0

    # The default benchmark surfaces only the dashboard methods: the two classical exact baselines.
    bench = client.post("/api/benchmark", json=spec).json()
    algos = {r["algorithm"] for r in bench["rows"]}
    assert "standard_bf" in algos and "johnson_dijkstra" in algos
    assert "spfa" not in algos  # extra baselines are headless-only now
    # Distances are exact across algorithms, so no spurious negative-cycle reports on a no-cycle graph.
    assert all(not r["negative_cycle"] for r in bench["rows"])

    # The full baseline set is still reachable when explicitly requested (headless experiments).
    full = client.post("/api/benchmark", json={**spec, "algorithms": ["standard_bf", "spfa"]}).json()
    assert "spfa" in {r["algorithm"] for r in full["rows"]}

    # Scenario should now be listed.
    listed = client.get("/api/scenarios").json()
    assert any(s["scenario_id"] == sc["scenario_id"] for s in listed)


def test_cycle_forensics_on_injected_cycle(client):
    spec = {"spec": {"kind": "synthetic", "n": 50, "density": 0.06, "neg_fraction": 0.3,
                     "seed": 7, "cycle": "reachable"}, "source": 0}
    out = client.post("/api/cycle", json=spec).json()
    assert out["has_cycle"] is True
    assert out["total_cost"] < 0


def test_ws_race_streams_frames(client):
    payload = {"spec": {"kind": "synthetic", "n": 60, "density": 0.07, "neg_fraction": 0.3, "seed": 2},
               "source": 0}
    with client.websocket_connect("/ws/race") as ws:
        ws.send_json(payload)
        meta = ws.receive_json()
        assert meta["type"] == "meta"
        assert "standard_bf" in meta["algorithms"]
        # Drain frames until done.
        saw_frame = False
        while True:
            msg = ws.receive_json()
            if msg["type"] == "frame":
                saw_frame = True
                assert "relaxed" in msg and "attempts" in msg
            elif msg["type"] == "done":
                break
        assert saw_frame
