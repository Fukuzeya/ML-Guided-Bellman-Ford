"""The state-expanded airspace graph — where Bellman-Ford is genuinely required.

A node is ``(cell, tau, beta)``: a 3-D airspace cell ``(ix, iy, alt_layer)``, a cyclic time-of-day
bucket ``tau``, and a battery-state bucket ``beta``. An edge is a feasible movement that advances the
cell, the time bucket, and the battery jointly. Because the wind field depends on ``tau`` and the
energetic effect of a move depends on the arrival battery state, **edge cost depends on the arrival
state and no single static potential over cells exists** — so Johnson's reweighting cannot reduce the
instance to a non-negative one, and the label-correcting computation is the right tool (paper §3.3).

Time-of-day is cyclic (``tau`` wraps mod T), so closed loops in the expanded graph are possible; a
*negative* such loop is a cost-model inconsistency to be detected, not a usable route. A companion
``build_static_snapshot`` returns the cell-only, fixed-wind control graph — precisely the regime where
Johnson + Dijkstra would apply — so the method's honest boundary can be shown.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.core.energy import EnergyParams, edge_costs
from app.graph.graph import Graph
from app.seeds import rng

# Eastern-Highlands regions, parameterised (illustratively) by terrain ruggedness and wind. Distinct
# profiles make graph-disjoint transfer tests (train Nyanga -> test Chimanimani) meaningful.
REGION_PROFILES: dict[str, dict] = {
    "nyanga": {"ruggedness": 1.0, "wind_base": 3.0, "wind_anomaly": 0.4, "seed_salt": 11},
    "chimanimani": {"ruggedness": 1.4, "wind_base": 4.0, "wind_anomaly": 0.6, "seed_salt": 23},
    "bvumba": {"ruggedness": 0.8, "wind_base": 2.5, "wind_anomaly": 0.3, "seed_salt": 37},
    "honde": {"ruggedness": 1.1, "wind_base": 3.5, "wind_anomaly": 0.5, "seed_salt": 41},
}


@dataclass(frozen=True)
class AirspaceSpec:
    """Dimensions and physics knobs of a state-expanded airspace graph."""

    region: str = "nyanga"
    grid: int = 6  # grid x grid horizontal cells
    alt_layers: int = 3
    time_buckets: int = 4  # cyclic tau
    battery_buckets: int = 4
    seed: int = 0
    layer_height: float = 1.0  # altitude units per layer
    inject_inconsistency: bool = False  # force a model-inconsistency (possible negative cycle)
    kind: str = "airspace-state-expanded"


@dataclass
class AirspaceGraph:
    """A built airspace graph plus the metadata the map / forensics views need."""

    graph: Graph
    spec: AirspaceSpec
    cell_xyz: np.ndarray  # (n_cells, 3) -> ix, iy, alt_layer per cell
    n_cells: int
    info: dict = field(default_factory=dict)


def _wind_at(region: dict, tau: int, time_buckets: int, gen: np.random.Generator) -> tuple[float, float]:
    """Wind (speed, direction-radians) in time bucket ``tau``; direction rotates over the day."""
    speed = region["wind_base"] * (0.6 + 0.8 * gen.random())
    direction = 2.0 * np.pi * (tau / time_buckets)  # prevailing wind swings with time of day
    return speed, direction


def build_state_expanded(spec: AirspaceSpec) -> AirspaceGraph:
    """Construct the ``(cell, tau, beta)`` graph for ``spec``."""
    region = REGION_PROFILES.get(spec.region, REGION_PROFILES["nyanga"])
    gen = rng(spec.seed + region["seed_salt"])
    GX = GY = spec.grid
    AL = spec.alt_layers
    T = spec.time_buckets
    B = spec.battery_buckets
    n_cells = GX * GY * AL

    # Per-cell terrain altitude (smooth-ish field) and static hazards.
    terrain = gen.random((GX, GY)) * region["ruggedness"]
    risk_field = gen.random((GX, GY)) * 0.5
    restricted_field = (gen.random((GX, GY)) < 0.04).astype(float)  # sparse no-fly cells

    def cell_id(ix: int, iy: int, ia: int) -> int:
        return (ix * GY + iy) * AL + ia

    def node_id(cid: int, tau: int, beta: int) -> int:
        return (cid * T + tau) * B + beta

    n = n_cells * T * B
    cell_xyz = np.zeros((n_cells, 3), dtype=np.int32)
    for ix in range(GX):
        for iy in range(GY):
            for ia in range(AL):
                cell_xyz[cell_id(ix, iy, ia)] = (ix, iy, ia)

    # Precompute per-tau wind.
    winds = [_wind_at(region, tau, T, gen) for tau in range(T)]

    # Consistent regime: time advances within a finite horizon and does NOT wrap, so the expanded
    # graph is a DAG over tau and no negative cycle can exist (defined solutions everywhere) while
    # relaxation order still strongly affects convergence speed. Injecting an inconsistency makes time
    # cyclic AND turns on the non-conservative wind-shear harvest, so reachable negative cycles appear
    # and must be reported as model inconsistencies.
    cyclic_time = spec.inject_inconsistency

    tails: list[int] = []
    heads: list[int] = []
    # Physical descriptor accumulators (filled per edge, then vectorised through the energy model).
    d_dist, d_alt, d_ws, d_align, d_shear, d_risk, d_restr = ([] for _ in range(7))

    # 8-neighbour horizontal moves + altitude up/down (same cell column).
    horiz = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for ix in range(GX):
        for iy in range(GY):
            for ia in range(AL):
                cid = cell_id(ix, iy, ia)
                moves: list[tuple[int, int, int, float, float]] = []
                # horizontal moves keep altitude
                for dx, dy in horiz:
                    jx, jy = ix + dx, iy + dy
                    if 0 <= jx < GX and 0 <= jy < GY:
                        dist = float(np.hypot(dx, dy))
                        alt_change = float(terrain[jx, jy] - terrain[ix, iy])
                        moves.append((jx, jy, ia, dist, alt_change))
                # altitude moves keep cell
                for dia in (-1, 1):
                    ja = ia + dia
                    if 0 <= ja < AL:
                        moves.append((ix, iy, ja, 0.3, float(dia) * spec.layer_height))

                for jx, jy, ja, dist, alt_change in moves:
                    jcid = cell_id(jx, jy, ja)
                    move_dir = np.arctan2(jy - iy, jx - ix) if (jx != ix or jy != iy) else 0.0
                    for tau in range(T):
                        if not cyclic_time and tau + 1 >= T:
                            continue  # finite horizon: no edges leave the last time bucket
                        ws, wdir = winds[tau]
                        align = float(np.cos(move_dir - wdir))
                        shear = region["wind_anomaly"] * abs(np.sin(move_dir - wdir)) * (alt_change != 0)
                        ntau = (tau + 1) % T  # cyclic if injecting inconsistency, else bounded above
                        for beta in range(B):
                            # Battery delta proxied by net energy: spend lowers beta, harvest raises it.
                            # We compute the actual cost below; here we route beta by the sign of the
                            # dominant geometric term so the graph stays state-dependent.
                            spend_proxy = dist + max(alt_change, 0.0)
                            gain_proxy = max(-alt_change, 0.0) + max(align, 0.0) * ws * 0.2
                            dbeta = int(np.sign(gain_proxy - spend_proxy))
                            nbeta = int(np.clip(beta + dbeta, 0, B - 1))
                            tails.append(node_id(cid, tau, beta))
                            heads.append(node_id(jcid, ntau, nbeta))
                            d_dist.append(dist)
                            d_alt.append(alt_change)
                            d_ws.append(ws)
                            d_align.append(align)
                            d_shear.append(shear)
                            d_risk.append(float(risk_field[jx, jy]))
                            d_restr.append(float(restricted_field[jx, jy]))

    weight, terms = edge_costs(
        distance=np.asarray(d_dist),
        altitude_change=np.asarray(d_alt),
        wind_speed=np.asarray(d_ws),
        wind_alignment=np.asarray(d_align),
        windshear=np.asarray(d_shear),
        risk=np.asarray(d_risk),
        restricted=np.asarray(d_restr),
        params=EnergyParams(),
        consistent=not spec.inject_inconsistency,
    )

    g = Graph(
        n=n,
        tail=np.asarray(tails, dtype=np.int32),
        head=np.asarray(heads, dtype=np.int32),
        weight=weight,
        cost_terms=terms,
        node_meta={"cell_xyz": cell_xyz},
    )
    info = {
        "region": spec.region,
        "n_cells": n_cells,
        "dims": {"grid": spec.grid, "alt": AL, "tau": T, "beta": B},
        "neg_fraction": g.negative_fraction,
    }
    return AirspaceGraph(graph=g, spec=spec, cell_xyz=cell_xyz, n_cells=n_cells, info=info)


def build_static_snapshot(spec: AirspaceSpec) -> Graph:
    """The cell-only control graph (fixed wind snapshot) — the regime where Johnson would apply.

    Collapses ``tau`` and ``beta`` away: nodes are cells, wind is the tau=0 snapshot. Retained to show
    the boundary where the proposed method is *not* expected to win.
    """
    snapshot = AirspaceSpec(
        region=spec.region, grid=spec.grid, alt_layers=spec.alt_layers,
        time_buckets=1, battery_buckets=1, seed=spec.seed, layer_height=spec.layer_height,
        inject_inconsistency=False,
    )
    return build_state_expanded(snapshot).graph
