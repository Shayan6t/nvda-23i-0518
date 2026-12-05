# Works locally and inside the container: `docker compose exec app make test` / `make train`.
PYTHON ?= python
export PYTHONPATH := src

.PHONY: test train serve
test:
	$(PYTHON) -m pytest -q tests

train:  ## retrain from DATASET_PATH through the quality gate (promotes only if it passes)
	$(PYTHON) -m nvda.lifecycle

serve:
	$(PYTHON) -m uvicorn nvda.api:app --host 0.0.0.0 --port 8000
