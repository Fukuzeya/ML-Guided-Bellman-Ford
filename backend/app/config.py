"""Runtime configuration.

Single source of truth for paths, the global RNG seed, and (from P4) database / Redis URLs.
Values come from environment variables or a local ``.env`` (see ``.env.example``); none are secret
at the P0-P3 stage. The simulation disclaimer is kept here so every layer can surface it verbatim.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project layout anchors (backend/ and the sibling data/ tree).
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent
DATA_DIR = PROJECT_DIR / "data"

DISCLAIMER = (
    "DECISION-SUPPORT SIMULATION ONLY - not a flight-control system. Routes are computed on "
    "abstract airspace graphs and must not be used to command real aircraft. Real RPAS operation "
    "in Zimbabwe is governed by the CAAZ framework and Statutory Instrument 271 of 2018."
)


class Settings(BaseSettings):
    """Environment-driven settings (prefixed ``SAFEAIR_``)."""

    model_config = SettingsConfigDict(
        env_prefix="SAFEAIR_",
        env_file=str(PROJECT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Reproducibility — fixed by default so every run is deterministic.
    seed: int = 1234

    # Data tree. ``data_dir`` is the single source of truth (override with SAFEAIR_DATA_DIR); the
    # subdirectories below are recomputed from it after load so a custom data_dir relocates everything
    # consistently. This matters in Docker, where the code lives at /app and the data volume is mounted
    # via SAFEAIR_DATA_DIR rather than inferred from the source-tree layout.
    data_dir: Path = DATA_DIR
    results_dir: Path | None = None
    scenarios_dir: Path | None = None
    cache_dir: Path | None = None
    models_dir: Path | None = None

    # Infra. The default is a local SQLite file so the API boots natively with no services; the Docker
    # stack overrides SAFEAIR_DATABASE_URL with Postgres+PostGIS and SAFEAIR_REDIS_URL with Redis.
    database_url: str = f"sqlite:///{(DATA_DIR / 'safeair.db').as_posix()}"
    redis_url: str = "redis://localhost:6379/0"

    # Auth toggle is intentionally OFF (single-user local demo).
    auth_enabled: bool = False
    auth_token: str = ""

    # Map token (supplied by the user at P6; unused before then).
    cesium_ion_token: str = ""

    @model_validator(mode="after")
    def _derive_subdirs(self) -> Settings:
        """Anchor all data subdirectories to ``data_dir`` unless explicitly overridden."""
        self.results_dir = self.results_dir or self.data_dir / "results"
        self.scenarios_dir = self.scenarios_dir or self.data_dir / "scenarios"
        self.cache_dir = self.cache_dir or self.data_dir / "cache"
        self.models_dir = self.models_dir or self.data_dir / "models"
        return self

    def ensure_dirs(self) -> None:
        """Create the data subtree if missing so writers never race on it."""
        for d in (self.results_dir, self.scenarios_dir, self.cache_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
