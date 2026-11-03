# CLAUDE.md — TriageKit

Read PROJECT_STRUCTURE.md first: it is the agreed plan (v2). Don't change architecture
decisions without asking.

## Key decisions (agreed)
- Free models only: one OpenAI-compatible client, fallback chain groq -> cerebras -> openrouter -> ollama.
  Groq default model `openai/gpt-oss-120b` (Llama 3.3 70B is no longer on Groq self-serve). Verify model names.
- Two LLM calls per ticket: classify, then draft. Escalation is deterministic rules (app/core/escalation.py), never a model output.
- Embeddings: fastembed local (BAAI/bge-small-en-v1.5), vectors in SQLite, hybrid BM25 + cosine.
- Frontend: Vite + React + TS + Tailwind + TanStack Query, served by FastAPI. Minimal: 4 pages.
- First helpdesk integration: Zendesk (Step 6). Write back internal notes only, never public replies.
- Only synthetic/public data. Store PII-masked text only.

## Status
- Step 1 done: scaffold, workspace config (app/workspace.py), synthetic tickets
  (eval/datasets/synthetic_labeled/demo_generic.csv, 96 rows, all verified=1 by the user),
  Bitext loader (scripts/prepare_public_dataset.py), TF-IDF and embedding baselines, eval harness.
- demo_generic category acc / macro-F1 (48 test): tfidf 0.250 / 0.236, embed 0.417 / 0.388.
- public_baseline (Bitext) scores ~1.0: templated text, near-duplicates across split. Sanity
  check only; don't quote it.
- Step 2 done: schemas, normalize, PII, escalation, app/config.py (provider chain),
  app/llm/ (client + fallback, ratelimit, SQLite cache at .cache/llm_cache.sqlite),
  classify.v1 + app/core/classifier.py, LLMPredictor, mocked tests + injection fixtures.
- LLM (groq gpt-oss-120b, classify.v1, zero-shot) on demo_generic test: category 0.833 / 0.830,
  priority 0.729 / 0.624, sentiment 0.771 / 0.611; ~590 in / 75 out tokens, ~2 s per ticket.
- Same eval on local ollama qwen3.5:4b (thinking off): category 0.667 / 0.629, priority
  0.708 / 0.638, sentiment 0.875 / 0.697; ~1.8 s per ticket on the RTX 3050 (100% GPU).
- Model names checked 2026-10-31: groq gpt-oss-120b live; openrouter has no free gpt-oss
  (default google/gemma-4-31b-it:free); cerebras unverified (no key).
- Dev machine: 8 GB RAM, RTX 3050 6 GB. Ollama default qwen3.5:4b; gpt-oss:20b does not fit.
  Qwen thinking must stay off (reasoning_effort="none"): with it, 140 s+ and often no answer.
  Ollama context 4096 tokens is enough for drafts too (~1.7K tokens per draft call).
  Memory is tight: loaded ollama model commits ~5.7 GB; run evals alone, `ollama stop` after.
  Ollama app's own "Model location" setting overrides OLLAMA_MODELS (copy already at
  D:\Ollama\models; user to switch the setting, then delete the C: copy).
- Step 3 done: KB of 19 articles (workspaces/demo_generic/kb, fictional, .example domains),
  app/ingestion/kb_loader.py (## sections -> chunks, id `<stem>#<n>`), app/db (SQLAlchemy,
  data/triagekit.sqlite, kb_chunks only), app/embeddings/store.py (incremental reindex by hash),
  app/core/retrieval.py (BM25 + cosine, RRF; category prepended to query), draft.v2 +
  drafter.py, grounding.py (citation subset), pipeline.py (process_ticket, no storage),
  skip_draft_categories in workspace.yaml, scripts/ingest_kb.py, eval/run_draft_eval.py.
- KB labels: eval/datasets/synthetic_labeled/demo_generic_kb.csv (kb_answerable,
  expected_sources by article stem; strict: answerable only if the KB directly addresses it).
- Step 3 test results (groq, classify.v1 + draft.v2): retrieval recall@4 0.969 / MRR 0.953,
  grounded 0.906 on answerable (source hit 1.0), abstained 0.900 on unanswerable, citations
  1.0, risk escalation P/R 1.0/1.0 (all-rules P 0.333: no_grounding escalations by design).
- Known gap: citation check can't catch a false sentence that cites a real source (qwen 4B
  invented "trial cannot be extended" on train). Covered offline by the judge eval below.
- Step 4 done: DB tables tickets/predictions/feedback (app/db/models.py; no workspaces table,
  YAML is the source of truth), app/core/processing.py (TriageService: ingest masks PII before
  storing + dedupe + embeds; Worker thread; resumes new/processing on start), app/core/
  corrections.py (agent-labeled similar tickets -> few-shot), app/api/* (all §8 routes; paste
  rate limit per app), app/main.py (serves frontend/dist at /), frontend/ (Vite 8, React 19,
  TanStack Query 5, React Router 7, Tailwind 4, TS 5.9; 4 pages, 7 components, types generated
  from frontend/openapi.json; a test fails if it is stale), workspaces/demo_generic/tickets.csv.
- Client hardening: Groq 400 json_validate_failed -> retry same provider without JSON mode.
- Feedback gain (test, k=3 train-split examples, groq): category 0.833 -> 0.833, priority
  0.729 -> 0.625 (-0.104), sentiment 0.771 -> 0.833 (+0.062, macro-F1 +0.232). Likely cause:
  neighbours share topic, not severity, and priority gets copied.
- classify.v2 (2026-11-03, user chose to keep it as default and report honestly): v1 prompt +
  app/core/prompts/classify.v2.examples.txt, appended only when examples exist; zero-shot is
  byte-identical and recorded as classify.v1 (cache valid). Train LOO (`run_feedback_eval
  --split train --out-dir <scratch>`): priority few-shot 0.771 (v1) -> 0.854 (v2). Test, run
  once: category 0.812, priority 0.667 (-0.062 vs zero-shot; v1 was -0.104), sentiment 0.833.
  corrections.top_k stays 3. Don't re-tune on test.
- Env quirks on the dev machine: NODE_ENV=production is set globally (npm skips devDeps: use
  `npm install --include=dev`); NODE_TLS_REJECT_UNAUTHORIZED=0 is set (insecure, flagged to user).
- Step 5 (partial): Dockerfile (node build -> python:3.12-slim, non-root, fastembed model baked
  in, $PORT, healthcheck; image 1.3 GB), .dockerignore, docker-compose.yml (host Ollama via
  host.docker.internal; optional `ollama` profile), scripts/seed_demo.py (export local DB ->
  workspaces/<ws>/seed/predictions.json, committed; load into empty DB at container start +
  KB index), README rewritten (results first, mermaid architecture), docs/design-decisions.md.
  Verified: container serves seeded demo without a key; with .env a live ticket triages.
- Git: repo https://github.com/ASHMITA489/triagekit (PRIVATE until the user decides to make it
  public for outreach), branch main, CI green on first push (python + frontend jobs).
- Hosting: HF Docker Spaces need PRO since ~Jul 2026; Koyeb needs a card. Chosen: Render free
  (render.yaml Blueprint: docker, free, singapore, healthCheckPath /api/health,
  autoDeployTrigger checksPass, LLM_CHAIN without ollama, GROQ_API_KEY prompted). Measured
  container peak 355 MB under a 512 MB limit. Fallback: local docker + `cloudflared tunnel`.
- Deployed: https://triagekit.onrender.com (verified 2026-11-02: seeded demo + live Groq ticket).
- Step 6 (items 1-3 done, pushed and live on Render 2026-11-03; vendor_zendesk verified there):
  - KB crawler: app/ingestion/web.py (robots.txt-aware Fetcher, 1 s delay, 429 Retry-After;
    `zendesk_help_center` via the public HC API; `crawl_site` same-host BFS), html_to_md.py,
    scripts/crawl_kb.py. KBSource types url | markdown_dir | zendesk_help_center. Snapshots in
    workspaces/<ws>/kb_snapshot/ (gitignored for copyright; baked into the Docker image).
  - workspaces/vendor_zendesk: 11 categories, 15 HC sections -> 441 articles, 1,155 chunks;
    20 synthetic tickets in tickets.csv.
  - Zendesk adapter: app/ingestion/zendesk_source.py + POST /api/webhooks/zendesk (HMAC
    signature, dedupe by `zendesk-<id>`, fetches the ticket if the body is empty). Write-back
    via TriageService.add_listener: internal note (public false) + optional triagekit_* tags.
    Retries only on 429 (a comment is not idempotent). Setup guide: docs/zendesk-setup.md.
    Zendesk trial not started yet (user starts it when ready).
  - Embedding speed: fastembed pads a batch to its longest text, so EMBED_BATCH defaults to 1
    (21 chunks/s, 241 MB vs batch 64: 4/s, 1.25 GB); cache saved every 64 texts (resumable).
  - Docker build crawls vendor_zendesk, indexes both KBs and seeds the demo DB: healthy in
    ~50 s at 0.1 CPU / 512 MB (was 132 s); live zendesk ticket peaked at 309 MB.
  - Worker test flake fixed: in-memory SQLite shares one connection; that test uses a file DB.
- LLM-as-judge (2026-11-03): eval/run_judge_eval.py + eval/prompts/judge.v1.txt, judge
  qwen/qwen3.8-27b on Groq (different family from the gpt-oss drafter; own quota), claims vs
  cited sources only. Dev on train = cached qwen 4B drafts (scratch). Test (30 gpt-oss drafts,
  run once): claims supported 0.951, faithful drafts 0.800, planted errors 12/12
  (demo_generic_planted_test.csv; train set 12/12), human spot-check agreement 4/7
  (demo_generic_judge_spotcheck.csv, labeled by the user). False alarms = true in KB but
  uncited section, or policy applied to a ticket date. Not re-tuned on test; a v2 (ticket facts
  allowed, "wrong section" separate) would be tuned on train.
- Still open: 90-second video
  (user), seed only covers the 48 test tickets,
  Zendesk env vars on Render (dashboard), then a live Zendesk test (update README limitation).

## Commands (Windows PowerShell, venv in .venv)
- Tests: `pytest -m "not slow"` (slow = needs model downloads)
- Lint: `ruff check .`
- Eval: `python -m eval.run_eval --dataset eval/datasets/synthetic_labeled/demo_generic.csv --workspace demo_generic --predictor tfidf`
- KB index: `python -m scripts.ingest_kb --workspace demo_generic [--query "..."]`
- KB crawl (remote sources, then index): `python -m scripts.crawl_kb --workspace vendor_zendesk [--no-index]`
- Drafts eval: `python -m eval.run_draft_eval --workspace demo_generic [--retrieval-only] [--split train --out-dir <scratch>]`
  Tune on `--split train` (with `--out-dir` elsewhere); run test once for the reported number.
- Feedback-gain eval: `python -m eval.run_feedback_eval --workspace demo_generic [--prompt-version classify.v1]`
  (tuning: `--split train --out-dir <scratch>`, leave-one-out on train)
- Judge eval (qwen/qwen3.8-27b on Groq, own quota; `$env:LLM_MAX_RETRIES='5'`):
  `python -m eval.run_judge_eval --workspace demo_generic [--run <pipeline run json>] [--planted <csv>] [--spot-check <csv>] [--out-dir <scratch>]`
- Run app: `python -m uvicorn app.main:app --port 8000` (UI at http://localhost:8000 after
  `cd frontend; npm install --include=dev; npm run build`). UI dev: `npm run dev` (:5173, proxies /api).
- API types: `python -m scripts.export_openapi` then `cd frontend; npm run gen-types`.
- Docker: `docker compose up --build` (:8000). Re-seed: `docker compose down -v`. Refresh the
  seed after prompt changes: triage tickets locally, then `python -m scripts.seed_demo export --workspace demo_generic`.

## Conventions
- Python 3.10+, ruff line length 100, pathlib everywhere (must work on Windows).
- New predictors implement eval/predictors.py `Predictor` (fit/predict). run_eval passes
  `workspace` and `target` to `get_predictor`; only the `llm` predictor uses them.
- LLM eval: `$env:LLM_CHAIN='groq'; $env:LLM_MAX_RETRIES='5'` then `--predictor llm`.
  LLM_CHAIN overrides the workspace chain. results.json keys on dataset:predictor, so run
  non-default providers with `--out-dir` elsewhere or they overwrite the Groq result.
  Reruns are free (cache); bump the prompt version file to force new calls.
- Labels live in app/labels.py; workspace categories come from workspace.yaml.
- Every eval run writes eval/results/results.json; keep offline eval and live feedback metrics separate.
