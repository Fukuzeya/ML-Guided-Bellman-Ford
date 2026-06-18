"""Model registry: versioned persistence of trained policies and their metrics.

Each save writes the calibrated model via joblib plus a JSON sidecar of metrics and provenance (seed,
feature columns, training metadata), so a benchmark result can always be traced back to the exact model
that produced it. At P4 this is mirrored into Postgres; the on-disk store is the source of truth now.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib

from app.config import get_settings
from app.ml.features import FEATURE_COLUMNS
from app.ml.train import ModelPolicy, TrainedPolicies


def _models_dir() -> Path:
    settings = get_settings()
    settings.ensure_dirs()
    return settings.models_dir


def save_policies(trained: TrainedPolicies, tag: str, extra: dict | None = None) -> dict[str, str]:
    """Persist both policies under ``tag``; returns the written file paths."""
    out = _models_dir()
    paths: dict[str, str] = {}
    for name, policy in (("lr", trained.lr), ("rf", trained.rf)):
        model_path = out / f"{tag}_{name}.joblib"
        joblib.dump(policy.model, model_path)
        paths[name] = str(model_path)
    meta = {
        "tag": tag,
        "created": datetime.now(UTC).isoformat(),
        "feature_columns": list(FEATURE_COLUMNS),
        "metrics": trained.metrics,
        "extra": extra or {},
        "paths": paths,
    }
    (out / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return paths


def load_policy(tag: str, which: str) -> ModelPolicy:
    """Load a single persisted policy (``which`` in {'lr','rf'}) by tag."""
    model_path = _models_dir() / f"{tag}_{which}.joblib"
    model = joblib.load(model_path)
    return ModelPolicy(which, model)


def load_meta(tag: str) -> dict:
    """Load the metrics/provenance sidecar for ``tag``."""
    return json.loads((_models_dir() / f"{tag}_meta.json").read_text())
