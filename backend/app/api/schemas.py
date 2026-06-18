"""Pydantic v2 request/response schemas with input validation on every endpoint.

Kept separate from the ORM so the wire contract is explicit and validated independently of storage.
Bounds (graph size, source counts) guard against accidentally requesting an intractable run.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SyntheticSpecIn(BaseModel):
    """Parameters for a controlled synthetic potential graph."""

    kind: Literal["synthetic"] = "synthetic"
    n: int = Field(50, ge=2, le=20000)
    density: float = Field(0.06, gt=0, le=1.0)
    neg_fraction: float = Field(0.3, ge=0, le=0.95)
    seed: int = 0
    cycle: Literal["off", "reachable", "unreachable"] = "off"
    altitude_variation: float = Field(1.0, ge=0)


class AirspaceSpecIn(BaseModel):
    """Parameters for a state-expanded Eastern-Highlands airspace graph."""

    kind: Literal["airspace"] = "airspace"
    region: Literal["nyanga", "chimanimani", "bvumba", "honde"] = "nyanga"
    # Bounds keep the state-expanded graph (|V| = grid^2 * alt * time * battery) tractable for the
    # interactive endpoints. A larger time horizon allows longer, more distant routes (each move
    # advances time), which the Live Demo uses; the route endpoint bounds heavy work adaptively.
    grid: int = Field(6, ge=2, le=12)
    alt_layers: int = Field(3, ge=1, le=5)
    time_buckets: int = Field(4, ge=1, le=20)
    battery_buckets: int = Field(4, ge=1, le=8)
    seed: int = 0
    inject_inconsistency: bool = False


SpecIn = SyntheticSpecIn | AirspaceSpecIn


class ScenarioOut(BaseModel):
    scenario_id: str
    kind: str
    n: int
    m: int
    density: float
    negative_fraction: float
    params: dict[str, Any]


class BenchmarkIn(BaseModel):
    spec: SpecIn = Field(discriminator="kind")
    sources: list[int] | None = Field(None, description="explicit sources; else stratified sample")
    n_sources: int = Field(5, ge=1, le=50)
    algorithms: list[str] | None = Field(None, description="subset; default = all baselines + oracle")
    model_tag: str | None = Field(None, description="registered policy tag to include guided runs")
    which: Literal["rf", "lr"] = Field("rf", description="which guided policy to run (RF or lighter LR)")
    g: int = Field(4, ge=0, le=32)
    repeats: int = Field(3, ge=1, le=20)


class RunRow(BaseModel):
    algorithm: str
    source: int
    attempts: int
    relaxations: int
    passes: int
    negative_cycle: bool
    total_time: float
    guidance_overhead: float
    # Per-phase decomposition (seconds) so the Honest-Overhead view can show where time goes.
    wall_time: float | None = None
    t_static: float | None = None
    t_inference: float | None = None
    t_guided: float | None = None
    t_convergence: float | None = None
    t_verification: float | None = None


class StatRow(BaseModel):
    baseline: str
    proposed_median: float
    baseline_median: float
    median_diff: float
    p_holm: float | None = None
    significant: bool | None = None
    effect_size_rank_biserial: float


class BenchmarkOut(BaseModel):
    scenario: ScenarioOut
    rows: list[RunRow]
    stats_attempts: list[StatRow]
    disclaimer: str


class CharacteriseIn(BaseModel):
    region: Literal["nyanga", "chimanimani", "bvumba", "honde"] = "chimanimani"
    seed: int = 1
    n_sources: int = Field(40, ge=1, le=200)


class CycleIn(BaseModel):
    spec: SpecIn = Field(discriminator="kind")
    source: int | None = None


class CycleOut(BaseModel):
    has_cycle: bool
    vertices: list[int] = []
    total_cost: float | None = None
    dominant_term: str | None = None
    reachable_from_source: bool | None = None
    loop: list[dict] = []  # cycle vertices with projected (x, y) so it can be drawn on the map


class TrainIn(BaseModel):
    sweep: Literal["small", "scaling", "density", "negfrac"] = "small"
    seed: int = 7
    g: int = Field(4, ge=1, le=16)
    rounds: int = Field(2, ge=1, le=5)


class GraphVizIn(BaseModel):
    spec: SpecIn = Field(discriminator="kind")
    source: int = 0
    max_nodes: int = Field(220, ge=10, le=600)


class RouteIn(BaseModel):
    spec: SpecIn = Field(discriminator="kind")
    source: int = 0
    target: int | None = Field(None, description="destination node; null = auto-pick farthest clinic")
    algorithms: list[str] | None = None
    model_tag: str | None = None
    g: int = Field(4, ge=0, le=32)
    repeats: int = Field(5, ge=1, le=20)


class MethodRunIn(BaseModel):
    """Run one method source->target for the interactive Live-Demo fly-and-compare experience."""

    spec: SpecIn = Field(discriminator="kind")
    source: int = 0
    target: int | None = Field(None, description="destination node; null = auto-pick farthest clinic")
    method: Literal["ml", "standard_bf", "johnson_dijkstra", "naive_dijkstra"] = "ml"
    model_tag: str | None = None
    g: int = Field(4, ge=0, le=32)
    repeats: int = Field(3, ge=1, le=20)


class PropagationIn(BaseModel):
    spec: SpecIn = Field(discriminator="kind")
    source: int = 0
    algorithms: list[str] = Field(
        default_factory=lambda: ["standard_bf", "early_stopping_bf"],
        description="pass-based algorithms to trace; 'mlbf' requires model_tag",
    )
    model_tag: str | None = None
    g: int = Field(4, ge=0, le=32)
    max_nodes: int = Field(220, ge=10, le=600)


class RaceIn(BaseModel):
    spec: SpecIn = Field(discriminator="kind")
    source: int = 0
    model_tag: str | None = None
    which: Literal["rf", "lr"] = "rf"
    g: int = Field(4, ge=0, le=32)


class PolicyCompareIn(BaseModel):
    """Compare LR/RF policy work against the offline oracle and Standard BF (objective 3)."""

    spec: SpecIn = Field(discriminator="kind")
    model_tag: str | None = None
    n_sources: int = Field(5, ge=1, le=30)
    g: int = Field(4, ge=0, le=32)


class ExactnessIn(BaseModel):
    """Verify exactness + cycle detection hold for any policy, incl. adversarial (objective 4)."""

    spec: SpecIn = Field(discriminator="kind")
    model_tag: str | None = None
    n_sources: int = Field(5, ge=1, le=30)
    g: int = Field(4, ge=0, le=32)
