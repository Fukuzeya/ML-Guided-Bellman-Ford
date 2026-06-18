# SafeAir-ZW developer convenience targets.
# Behind the TLS-intercepting proxy, pip needs the --trusted-host flags baked into `install`.

PIP_TRUSTED := --trusted-host pypi.org --trusted-host files.pythonhosted.org

.PHONY: help install test lint fmt sweep characterise services down

help:
	@echo "install      - pip install backend deps (TLS-proxy safe)"
	@echo "test         - run backend pytest suite"
	@echo "lint         - ruff + black --check"
	@echo "fmt          - ruff --fix + black"
	@echo "sweep        - run the small experiment sweep (writes data/results)"
	@echo "characterise - negative-cycle / defined-solution characterisation"
	@echo "services     - boot postgres + redis (dev compose)"
	@echo "down         - stop dev compose"

install:
	cd backend && pip install -r requirements.txt $(PIP_TRUSTED)

test:
	cd backend && python -m pytest

lint:
	cd backend && ruff check . && black --check .

fmt:
	cd backend && ruff check --fix . && black .

sweep:
	cd backend && python -m app.experiments.cli run --sweep small --seed 7

characterise:
	cd backend && python -m app.graph.negcycle_characterise --scenario chimanimani

services:
	docker compose -f docker-compose.dev.yml up postgres redis

down:
	docker compose -f docker-compose.dev.yml down
