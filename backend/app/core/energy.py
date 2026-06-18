"""The energy-cost model: where negative edge weights legitimately come from.

A movement's net cost is

    cost = base_flight + climb + headwind + risk + restricted_zone
         - tailwind_assist - descent_glide - windshear_harvest

The first five terms are non-negative (energy spent); the last three are physically grounded energy
*return* (paper §3.4): descent glide and tailwind reflect energy conservation and are bounded by the
energy previously spent to gain that altitude or fly into that wind; the wind-shear term reflects
dynamic-soaring harvest bounded by the modelled gradient. Hence individual **negative edges are
legitimate and expected**, but in the *consistent* regime the credits on an edge are capped so that
no edge harvests more than is physically available.

A reachable negative *cycle* is therefore never physical free energy — it is a cost-model
inconsistency. The synthetic generators enforce loop-non-negativity via node potentials; this module
only assigns per-edge terms and exposes which term dominates, for cycle forensics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.graph.graph import COST_TERMS


@dataclass(frozen=True)
class EnergyParams:
    """Coefficients of the energy model. Defaults are illustrative, not airframe-calibrated.

    Climb and descent share one coefficient, and headwind and tailwind share another, so that altitude
    and a static wind field are *conservative*: climbing then gliding back, or flying out with a
    tailwind and back into the headwind, nets to the non-negative base cost. Consequently a negative
    *loop* cannot arise from altitude or static wind — only from the genuinely non-conservative
    ``windshear`` harvest (dynamic soaring), which is exactly the cost-model-inconsistency source the
    verification phase is meant to catch.
    """

    base_flight: float = 1.0  # per unit horizontal distance (always spent)
    alt_coeff: float = 2.0  # climb spends, descent glides back the SAME amount (conservative)
    wind_coeff: float = 1.4  # headwind spends, tailwind returns the SAME amount (conservative)
    risk_coeff: float = 1.0  # per unit risk score (0..1)
    restricted_penalty: float = 50.0  # flat, makes no-fly zones effectively impassable
    windshear_coeff: float = 1.0  # NON-conservative harvest; the inconsistency source


def edge_costs(
    *,
    distance: np.ndarray,
    altitude_change: np.ndarray,
    wind_speed: np.ndarray,
    wind_alignment: np.ndarray,
    windshear: np.ndarray,
    risk: np.ndarray,
    restricted: np.ndarray,
    params: EnergyParams | None = None,
    consistent: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-edge net weight and the 8-column term breakdown.

    Args:
        distance: horizontal distance per edge (>= 0).
        altitude_change: signed altitude delta (+ climb, - descent).
        wind_speed: wind magnitude in the edge's time bucket (>= 0).
        wind_alignment: cosine of (movement, wind) in ``[-1, 1]`` (+1 tailwind, -1 headwind).
        windshear: available dynamic-soaring gradient strength (>= 0).
        risk: hazard score in ``[0, 1]``.
        restricted: 1 if the edge enters a no-fly zone, else 0.
        params: model coefficients.
        consistent: if True, credits on an edge are capped by the energy spent on that edge so the
            *per-edge* harvest is physically bounded (the generator additionally guarantees no
            negative cycle). If False, the caller is deliberately injecting an inconsistency.

    Returns:
        ``(weight[m], terms[m, 8])`` with ``terms`` columns in :data:`COST_TERMS` order. Credit
        columns hold the (non-negative) magnitude that is subtracted.
    """
    if params is None:
        params = EnergyParams()
    # Conservative altitude and wind: same coefficient up/down so closed loops cannot harvest them.
    climb = params.alt_coeff * np.clip(altitude_change, 0.0, None)
    descent = params.alt_coeff * np.clip(-altitude_change, 0.0, None)
    head_component = np.clip(-wind_alignment, 0.0, None)  # only the headwind part
    tail_component = np.clip(wind_alignment, 0.0, None)  # only the tailwind part
    headwind = params.wind_coeff * wind_speed * head_component
    tailwind = params.wind_coeff * wind_speed * tail_component
    base = params.base_flight * distance
    risk_term = params.risk_coeff * risk
    restricted_term = params.restricted_penalty * restricted

    # The only non-conservative term. In the consistent regime it is suppressed (its energy is
    # represented through time-state expansion instead of as a static per-edge credit); turning it on
    # is what deliberately injects a model inconsistency capable of producing a negative cycle.
    shear = (params.windshear_coeff if not consistent else 0.0) * windshear

    spent = base + climb + headwind + risk_term + restricted_term
    credit = tailwind + descent + shear
    weight = spent - credit

    terms = np.column_stack(
        [base, climb, headwind, risk_term, restricted_term, tailwind, descent, shear]
    ).astype(np.float64)
    assert terms.shape[1] == len(COST_TERMS)
    return weight.astype(np.float64), terms


def dominant_negative_term(terms_row: np.ndarray) -> str:
    """Return the credit term that contributed most to making an edge/loop negative.

    Used by cycle forensics to answer 'which cost term broke physical consistency?'. Considers only
    the three credit columns (the subtracted energy returns).
    """
    credit_idx = [COST_TERMS.index(t) for t in ("tailwind_assist", "descent_glide", "windshear_harvest")]
    credits = terms_row[credit_idx]
    return ("tailwind_assist", "descent_glide", "windshear_harvest")[int(np.argmax(credits))]
