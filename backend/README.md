# SafeAir-ZW — Backend (P0–P3)

Safe **ML-Guided Bellman-Ford**: a decision-support **simulation** (never flight control) that
benchmarks a correctness-preserving, machine-learning-guided Bellman-Ford on energy-aware medical-drone
routing over Zimbabwe's Eastern Highlands. Implements Chapters 3–4 of the accompanying paper
([../docs/safeair-paper.md](../docs/safeair-paper.md)).

> **DECISION-SUPPORT SIMULATION ONLY** — not a flight-control system. Real RPAS operation in Zimbabwe is
> governed by the CAAZ framework and Statutory Instrument 271 of 2018.

## The central guarantee

The ML policy **only reorders which edges are relaxed** during an initial *guided* phase. A deterministic
*exact-convergence* phase and a final *verification* pass own all correctness, so **any** policy —
well-trained, random, or adversarial — yields exactly standard Bellman-Ford's distances and negative-cycle
verdict. A bad policy can only waste time. Inference is **batched once per pass** (a relaxation is ~2 adds
+ 1 compare), and the full overhead `T_total = T_static + T_inference + T_guided + T_convergence +
T_verification` is always reported — the method is *expected to lose* on small graphs, shown honestly.

A reachable negative **cycle** is reframed as a **cost-model validation signal** (reject route + re-plan),
never free energy.

## Layout

```
app/
├── core/      shared Numba relaxation kernels (_kernels.py); energy model; all 8 algorithms;
│              the 3-phase proposed method (ml_guided_bellman_ford.py); cycle forensics; metrics; policy API
├── graph/     Graph container; synthetic potential-graph generator; state-expanded (cell,tau,beta)
│              airspace builder; negative-cycle / defined-solution characterisation
├── ml/        Table-3.2 features; on-policy + order-invariant labels; imbalance handling; LR/RF training
│              with calibration; batched inference; SHAP/permutation interpretability; model registry
├── experiments/  paired runner; sweeps; leakage-safe splits; Wilcoxon+Holm/bootstrap/effect-size stats;
│              CSV/LaTeX/figure export; the CLI exit gate
└── tests/     53 tests — correctness invariants first (pytest + hypothesis)
```

The **single shared relaxation primitive** (`app/core/_kernels.py::_relax`) is the only place a distance is
ever written; every algorithm relaxes through it, so benchmarks compare *scheduling*, not implementations.

## Algorithms (one relaxation core)

Standard BF · Early-stopping BF · Static-order BF (weight-asc / negative-first / descent-first) · SPFA ·
Johnson+Dijkstra (the honest "you don't need BF here" boundary) · Logistic-Regression-guided ·
Random-Forest-guided · Oracle ordering (offline upper bound).

## Setup (behind a TLS-intercepting proxy)

```bash
pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org
```

## Verify (P0–P3 exit gate)

```bash
# 1. Correctness invariants (bit-for-bit ML≡standard BF, adversarial-still-exact, all agree on cycles)
python -m pytest

# 2. Train + benchmark + export (CSV, LaTeX, three 300-dpi figures) + the honest-overhead verdict
python -m app.experiments.cli run --sweep small --seed 7

# 3. Safety: defined-solution-fraction characterisation (consistent DAG vs injected inconsistency)
python -m app.graph.negcycle_characterise --scenario chimanimani
```

Representative findings (small sweep): vs textbook Standard BF the guided method removes ~50×+ of the work
(growing with |V|) at identical distances; vs the near-free early-stopping / SPFA baselines it *loses*
after overhead — exactly the regime the paper predicts. Airspace characterisation: the consistent
finite-horizon build is a pure DAG (defined-solution fraction 1.0); injecting the non-conservative
wind-shear harvest makes time cyclic and produces a pervasive reachable negative cycle (defined-solution
fraction → 0), reported as a model inconsistency with the offending cost term named.

## Reproducibility

Single global seed (`app/seeds.py`), content-addressed scenario IDs, pinned versions
(`requirements.txt`), deterministic generators, and persisted models + metrics
(`data/models/<tag>_meta.json`). Artefacts land in `../data/results/`.

## Roadmap

P0–P3 (this) → **P4** DB + REST/WebSocket API + RQ worker → **P5–P7** Angular dashboard (scenario, map,
race, cycle forensics, honest overhead, scaling, model interpretability) → **P8** real cached Zimbabwe
data → **P9** CI, observability, e2e, docs.
