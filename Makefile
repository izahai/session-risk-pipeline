PYTHON ?= python3
VENV := .venv
VENV_PY := $(VENV)/bin/python
PYTHONPATH := src
INPUT_CSV := $(or $(PIPELINE_INPUT_CSV),stream_sessions.csv)
TRAIN_FILE := $(or $(TRAIN_CSV),sessions_train.csv)

.PHONY: help setup run train test inspect docker-run clean

help:
	@echo "Available targets:"
	@echo "  make setup       Create $(VENV) and install pinned dependencies"
	@echo "  make run         Run streaming scoring pipeline (uses committed model; set PIPELINE_INPUT_CSV if needed)"
	@echo "  make inspect     Print pipeline summary, sample scored rows, and dead-letter entries"
	@echo "  make test        Run unit and failure-mode test suite (no external CSV required)"
	@echo "  make train       Retrain model from sessions_train.csv and regenerate artifacts/"
	@echo "  make docker-run  Build Docker image and run streaming pipeline in a clean container"
	@echo "  make clean       Remove generated output/ and cache files (preserves artifacts/)"

setup:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt

run:
	@test -x $(VENV_PY) || (echo "Virtualenv not found. Run 'make setup' first." && exit 1)
	@test -f "$(INPUT_CSV)" || (echo "Input stream file '$(INPUT_CSV)' not found. Copy stream_sessions.csv into the project root or run: PIPELINE_INPUT_CSV=/path/to/stream_sessions.csv make run" && exit 1)
	PYTHONPATH=$(PYTHONPATH) $(VENV_PY) -m risk_pipeline.cli stream

train:
	@test -x $(VENV_PY) || (echo "Virtualenv not found. Run 'make setup' first." && exit 1)
	@test -f "$(TRAIN_FILE)" || (echo "Training file '$(TRAIN_FILE)' not found. Copy sessions_train.csv into the project root or run: TRAIN_CSV=/path/to/sessions_train.csv make train" && exit 1)
	PYTHONPATH=$(PYTHONPATH) $(VENV_PY) -m risk_pipeline.cli train

test:
	@test -x $(VENV_PY) || (echo "Virtualenv not found. Run 'make setup' first." && exit 1)
	PYTHONPATH=$(PYTHONPATH) $(VENV_PY) -m pytest -v

inspect:
	@test -f output/pipeline_summary.json || (echo "No output found. Run 'make run' first." && exit 1)
	@echo "=== Pipeline Summary ==="
	@cat output/pipeline_summary.json
	@echo "=== First 5 Scored Sessions (output/scored_sessions.csv) ==="
	@head -n 6 output/scored_sessions.csv
	@echo "=== Dead-Letter Queue Entries (output/dead_letter.jsonl) ==="
	@cat output/dead_letter.jsonl

docker-run:
	@test -f "$(INPUT_CSV)" || (echo "Input stream file '$(INPUT_CSV)' not found. Copy stream_sessions.csv into the project root or run: PIPELINE_INPUT_CSV=/path/to/stream_sessions.csv make docker-run" && exit 1)
	docker build -t risk-pipeline .
	mkdir -p output
	docker run --rm \
		-v "$$(cd "$$(dirname "$(INPUT_CSV)")" && pwd)/$$(basename "$(INPUT_CSV)"):/app/stream_sessions.csv:ro" \
		-v "$$(pwd)/output:/app/output" \
		risk-pipeline

clean:
	rm -rf output .pytest_cache
	find src tests -type d -name "__pycache__" -exec rm -rf {} +
