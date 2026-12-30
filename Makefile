# ============================================================
# Makefile — Cloud-Only Clinical Differential Diagnosis
# ============================================================

PYTHON := python
PIP := pip
PYTEST := pytest
UVICORN := uvicorn

DATA_INPUT := data/raw/case_reports.jsonl
OUTPUT_DIR := results/

.PHONY: help install setup-env build-kb run-pipeline serve serve-dev demo test test-cov docker-up docker-down clean

help:
	@echo ""
	@echo "  make install       — Install lightweight Python dependencies (no GPU/ML bloat)"
	@echo "  make setup-env     — Copy .env.example -> .env"
	@echo "  make build-kb      — Build zero-model TF-IDF knowledge base index"
	@echo "  make run-pipeline  — Run end-to-end cloud diagnosis pipeline CLI"
	@echo "  make serve         — Start FastAPI inference server"
	@echo "  make serve-dev     — Start FastAPI server with hot-reload"
	@echo "  make demo          — Start Gradio clinical workstation UI"
	@echo "  make test          — Run test suite"
	@echo "  make test-cov      — Run tests with coverage report"
	@echo "  make docker-up     — Launch lightweight Docker stack (no GPU)"
	@echo "  make docker-down   — Stop Docker containers"
	@echo "  make clean         — Remove temporary caches"
	@echo ""

install:
	$(PIP) install -r requirements.txt

setup-env:
	@if [ ! -f .env ]; then cp .env.example .env; fi

build-kb:
	$(PYTHON) scripts/build_kb_index.py \
		--input data/knowledge_base/disease_descriptions.jsonl \
		--output data/knowledge_base/kb_index

run-pipeline:
	$(PYTHON) scripts/run_pipeline.py \
		--input $(DATA_INPUT) \
		--mode cot \
		--use_rag \
		--output $(OUTPUT_DIR)

serve:
	$(UVICORN) src.api.main:app --host 0.0.0.0 --port 8000 --workers 1 --log-level info

serve-dev:
	$(UVICORN) src.api.main:app --host 0.0.0.0 --port 8000 --reload --log-level debug

demo:
	$(PYTHON) src/demo/app.py

test:
	$(PYTEST) tests/ -v --tb=short

test-cov:
	$(PYTEST) tests/ -v --cov=src --cov-report=term-missing --cov-report=html:results/coverage_report

docker-up:
	docker compose -f docker/docker-compose.yml up -d --build

docker-down:
	docker compose -f docker/docker-compose.yml down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
