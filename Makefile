# On Windows without make, run the commands after each target directly.
PY ?= python

.PHONY: install test lint data kb eval eval-llm eval-retrieval eval-drafts eval-feedback eval-public
.PHONY: dev frontend gen-types

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -m "not slow"

lint:
	$(PY) -m ruff check .

data:
	$(PY) -m scripts.prepare_public_dataset

eval:
	$(PY) -m eval.run_eval --dataset eval/datasets/synthetic_labeled/demo_generic.csv --workspace demo_generic --predictor tfidf
	$(PY) -m eval.run_eval --dataset eval/datasets/synthetic_labeled/demo_generic.csv --workspace demo_generic --predictor embed

eval-llm:
	LLM_CHAIN=groq LLM_MAX_RETRIES=5 $(PY) -m eval.run_eval --dataset eval/datasets/synthetic_labeled/demo_generic.csv --workspace demo_generic --predictor llm

kb:
	$(PY) -m scripts.ingest_kb --workspace demo_generic

eval-retrieval:
	$(PY) -m eval.run_draft_eval --workspace demo_generic --retrieval-only

eval-drafts:
	LLM_CHAIN=groq LLM_MAX_RETRIES=6 $(PY) -m eval.run_draft_eval --workspace demo_generic

eval-feedback:
	LLM_CHAIN=groq LLM_MAX_RETRIES=6 $(PY) -m eval.run_feedback_eval --workspace demo_generic

# API on :8000 (serves frontend/dist at / once built). For UI work run `npm run dev` in frontend/.
dev:
	$(PY) -m uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm install --include=dev && npm run build

# FastAPI OpenAPI -> frontend/src/api/schema.d.ts (never hand-write API types)
gen-types:
	$(PY) -m scripts.export_openapi
	cd frontend && npm run gen-types

eval-public:
	$(PY) -m eval.run_eval --dataset eval/datasets/public_baseline.csv --predictor tfidf
	$(PY) -m eval.run_eval --dataset eval/datasets/public_baseline.csv --predictor embed
