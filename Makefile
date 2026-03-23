PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

.PHONY: setup ingest-data build-index api ui test docker-build docker-up docker-down docker-logs docker-build-openai-index

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

ingest-data:
	$(PY) scripts/ingest_ukrf_html.py

build-index:
	$(PY) scripts/build_index.py

api:
	$(PY) -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	$(PY) -m streamlit run app/streamlit_app.py --server.port 8501

test:
	$(PY) -m pytest -q

docker-build:
	docker compose build

docker-up:
	docker compose up --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

docker-build-openai-index:
	docker compose run --rm api python scripts/build_index.py --backend openai
