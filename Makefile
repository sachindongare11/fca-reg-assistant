PY := .venv/bin/python

.PHONY: install ingest ingest-synthetic ingest-pdf ingest-api sample test up index retrieval-eval ask eval eval-questions api ui docker-up docker-down

install:
	python3.11 -m venv .venv
	$(PY) -m pip install -e ".[dev]"

# SOURCE=synthetic (default) or SOURCE=pdf (reads data/raw/*.pdf)
SOURCE ?= synthetic
ingest:
	$(PY) -m fca_rag.ingest --source $(SOURCE)

ingest-synthetic:
	$(PY) -m fca_rag.ingest --source synthetic

ingest-pdf:
	$(PY) -m fca_rag.ingest --source pdf

N ?= 8
sample:
	$(PY) -m fca_rag.ingest.sample -n $(N)

test:
	$(PY) -m pytest -q

# Official Handbook API (needs FCA_HANDBOOK_API_KEY in .env); cached in data/raw/api/
ingest-api:
	$(PY) -m fca_rag.ingest --source api --fetch

up:
	docker compose up -d db

index:
	$(PY) -m fca_rag.index

retrieval-eval:
	$(PY) -m fca_rag.eval.retrieval

# make ask Q="What does SYSC 6.1.1R require?"
ask:
	$(PY) -m fca_rag.generate "$(Q)"

# Full evaluation: all retrieval configs, writes eval/results/<timestamp>.json + .md
eval:
	$(PY) -m fca_rag.eval.run

eval-questions:
	$(PY) -m fca_rag.eval.build_questions

# Native run (fast on Apple silicon: models use the GPU). Needs `make up` for Postgres.
api:
	$(PY) -m uvicorn fca_rag.api.main:app --port 8000

ui:
	API_URL=http://localhost:8000 $(PY) -m streamlit run src/fca_rag/ui/app.py

# Whole system in Docker: db + api + ui
docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
