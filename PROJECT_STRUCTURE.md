# Support Ticket Triage Copilot — Project Structure (v2)

> Working title: **TriageKit** (rename freely).
> An AI agent-assist layer that classifies support tickets, scores priority and sentiment, drafts **grounded** replies with cited sources, escalates risky tickets to a human, and learns from agent corrections. Built as a reusable, config-driven, helpdesk-agnostic core. **Runs entirely on free models and free hosting.**

**v2 changes:** React (minimal) frontend served by FastAPI · free-model provider chain (no paid APIs) · Zendesk as first integration · two-call pipeline (classify → draft) · rules-only escalation · SQLite-stored embeddings with hybrid search · fixed eval leakage · expanded data model.

---

## 1. Goal and positioning

**Purpose:** a portfolio project to approach **helpdesk / CX software vendors** (Zendesk first, then Freshdesk, Intercom, Help Scout, Front, Gorgias, and smaller players) and show hands-on work in their product space.

| Vendor concern | Project answer |
|---|---|
| Does it plug into a helpdesk? | Adapter layer (CSV, webhook, Zendesk adapter + sidebar app) |
| Is it multi-tenant / configurable? | Workspace config: categories, priority rubric, escalation rules, tone, KB |
| Can you trust the AI? | Grounded drafts with verified citations, confidence, rule-based escalation with reasons |
| Is quality measured? | Eval harness, baseline vs LLM, metrics page |
| Does it improve over time? | Feedback loop with retrieved few-shot corrections, measured without leakage |
| Is it production-minded? | Tracing, prompt versioning, PII masking, tests, CI, Docker |
| Does it cost anything to run? | Free-tier models with fallback chain + local Ollama; cost per ticket reported as $0 with token counts |

**Headline pitch:** "A helpdesk-agnostic triage and agent-assist engine, evaluated on N tickets, with grounded replies, safe escalation, and a feedback loop — running on free open models. Demoed inside Zendesk against your public help center."

---

## 2. Scope

### MVP (must ship)
- Ticket ingestion: CSV upload, paste box, REST endpoint
- Classification into workspace-defined categories, plus priority, sentiment, confidence
- Grounded draft reply with source snippets shown and citations verified
- Rule-based escalation with visible reasons
- React dashboard: inbox, ticket detail, edit/use response, correct/wrong with category + priority fix
- Feedback storage and reuse as few-shot examples
- Metrics page and offline eval script
- Live deploy, video, README

### Stretch
- Zendesk adapter (webhook + internal-note write-back) — **first stretch item**
- Zendesk sidebar app (ZAF) showing triage + draft inside the agent workspace
- Additional vendor workspaces

### Explicitly out of scope
- Auth and user management, billing, real-time websockets, auto-sending replies, fine-tuning, paid model APIs, UI component libraries beyond the minimal set below, fancy analytics

---

## 3. Free-model strategy

All model calls go through **one OpenAI-compatible client** (`base_url` + `model` + key from config). Every provider below exposes an OpenAI-compatible endpoint, so switching is a config change.

| Role | Primary | Fallback | Notes |
|---|---|---|---|
| Classify + draft | Groq free tier — `openai/gpt-oss-120b` (or `gpt-oss-20b` for speed) | Cerebras free tier → OpenRouter `:free` models → Ollama local | Llama 3.3 70B moved off Groq's self-serve tiers in Aug 2026; **verify model names before each release** |
| LLM-as-judge (eval only) | A *different* free model from the drafter (e.g. Gemini free tier or another OpenRouter free model) | Ollama | Avoids the model grading itself |
| Embeddings | `fastembed` local (e.g. `BAAI/bge-small-en-v1.5`, ONNX) | — | Free, offline, no torch; small Docker image |
| Bulk eval runs | Ollama local (e.g. Qwen / gpt-oss-20b) | Free tier with throttling | Keeps hosted daily quotas for the live demo |

Rules:
- **Fallback chain** in config: on 429 / 5xx / timeout, try the next provider; log which one answered.
- **Response cache** keyed on `(model, prompt_version, prompt_hash)` — makes eval reruns and the demo free and stable.
- **Concurrency limiter + retry with backoff**, tuned to free-tier RPM (~20–30 RPM typical; daily caps ~1,000 requests on several providers — verify current limits).
- Free tiers on some providers may use prompts for training: only synthetic/public data ever goes in (already a project rule).
- Cost reporting: tokens in/out per ticket and "$0 on free tier"; optionally an *equivalent* paid-tier cost estimate for vendors.

---

## 4. Repository layout

```
triagekit/
├── README.md                     # results table + demo link on first screen
├── PROJECT_STRUCTURE.md
├── LICENSE
├── .env.example                  # provider keys (all free tiers), Zendesk creds
├── docker-compose.yml            # app + optional ollama
├── Dockerfile                    # multi-stage: build React → serve from FastAPI
├── Makefile                      # dev, test, eval, seed, gen-types
├── pyproject.toml
├── .github/workflows/ci.yml      # ruff, pytest, frontend typecheck + build
│
├── app/
│   ├── main.py                   # FastAPI entrypoint; serves frontend/dist at /
│   ├── config.py                 # settings, env loading, provider chain
│   ├── api/
│   │   ├── tickets.py            # ingest, list, detail, feedback, reprocess
│   │   ├── workspaces.py         # list/select workspace, reindex
│   │   ├── metrics.py            # offline eval results + live agreement stats
│   │   └── webhooks.py           # generic + zendesk receivers
│   ├── core/
│   │   ├── pipeline.py           # orchestrates the per-ticket flow (see §5)
│   │   ├── pii.py                # mask emails, phones, card-like numbers (masked text only is stored)
│   │   ├── classifier.py         # LLM classifier (few-shot from corrections)
│   │   ├── drafter.py            # grounded reply generation
│   │   ├── grounding.py          # citation subset check, no-answer path
│   │   ├── retrieval.py          # hybrid KB search (BM25 + vector) + similar-corrections search
│   │   ├── escalation.py         # deterministic rules engine (config-driven)
│   │   ├── schemas.py            # Pydantic: Classification, Draft, API models
│   │   └── prompts/
│   │       ├── classify.v1.txt
│   │       └── draft.v1.txt
│   ├── llm/
│   │   ├── client.py             # OpenAI-compatible client + fallback chain
│   │   ├── ratelimit.py          # per-provider concurrency + backoff
│   │   └── cache.py              # response cache
│   ├── embeddings/
│   │   ├── embedder.py           # fastembed wrapper
│   │   └── store.py              # vectors in SQLite, brute-force cosine (sqlite-vec optional)
│   ├── ingestion/
│   │   ├── base.py               # TicketSource adapter interface
│   │   ├── normalize.py          # strip HTML, quoted reply chains, signatures
│   │   ├── csv_source.py
│   │   ├── paste_source.py
│   │   ├── webhook_source.py     # generic JSON webhook
│   │   ├── zendesk_source.py     # stretch: webhook/poll + internal-note write-back
│   │   └── kb_loader.py          # URL crawl (robots.txt-aware) + markdown/PDF → chunks
│   ├── db/
│   │   ├── models.py             # SQLAlchemy models (create_all for MVP)
│   │   └── session.py
│   └── observability/
│       └── tracing.py            # per-ticket trace: prompt ver, provider, model, latency, tokens
│
├── frontend/                     # Vite + React + TypeScript (minimal)
│   ├── package.json
│   ├── vite.config.ts            # dev proxy → FastAPI
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       ├── App.tsx               # routes + layout shell
│       ├── api/
│       │   ├── client.ts         # fetch wrapper + TanStack Query hooks
│       │   └── schema.d.ts       # generated from FastAPI OpenAPI (openapi-typescript)
│       ├── pages/
│       │   ├── Inbox.tsx         # ticket table + filters (category, priority, confidence, escalated)
│       │   ├── TicketDetail.tsx  # text | AI output | sources | escalation reasons | actions
│       │   ├── Metrics.tsx       # offline eval vs live agreement, acceptance, escalation
│       │   └── Workspace.tsx     # config view, KB status, reindex, ingest CSV/paste
│       └── components/
│           ├── TicketTable.tsx
│           ├── Filters.tsx
│           ├── Badges.tsx        # category, priority, sentiment, escalation
│           ├── SourceCard.tsx    # cited KB snippet with link
│           ├── DraftEditor.tsx
│           ├── FeedbackPanel.tsx
│           └── MetricCard.tsx
│
├── zendesk_app/                  # stretch: ZAF sidebar app (React, reuses components)
│   ├── manifest.json
│   └── src/
│
├── workspaces/
│   ├── _template/
│   │   ├── workspace.yaml
│   │   └── kb/
│   ├── demo_generic/
│   │   ├── workspace.yaml
│   │   ├── kb/
│   │   └── tickets.csv
│   └── vendor_zendesk/           # first vendor workspace, from public help center only
│       ├── workspace.yaml
│       ├── kb/
│       └── tickets.csv
│
├── eval/
│   ├── datasets/
│   │   ├── public_baseline.csv   # Bitext / Kaggle subset
│   │   ├── label_map.yaml        # public labels → workspace categories
│   │   └── synthetic_labeled/    # hand-verified tickets per workspace, with train/test split
│   ├── prompts/
│   │   └── judge.v1.txt          # LLM-as-judge (eval only)
│   ├── run_eval.py               # classification, grounding, hallucination, escalation, latency/tokens
│   ├── baseline.py               # fastembed embeddings + logistic regression
│   ├── results/
│   │   ├── results.json          # read by /metrics
│   │   └── results.md            # table pasted into README
│   └── notebooks/
│       └── confusion_matrix.ipynb
│
├── scripts/
│   ├── generate_synthetic_tickets.py
│   ├── ingest_kb.py
│   ├── seed_demo.py              # runs at container start; precomputed predictions for seeded tickets
│   └── onboard_workspace.py      # scaffold a vendor workspace from a help-center URL
│
├── tests/
│   ├── fixtures/                 # recorded LLM responses, prompt-injection cases
│   ├── test_pii.py
│   ├── test_schemas.py
│   ├── test_escalation.py
│   ├── test_retrieval.py
│   ├── test_grounding.py
│   ├── test_llm_fallback.py
│   ├── test_pipeline.py          # mocked LLM client
│   └── test_ingestion.py
│
└── docs/
    ├── architecture.png
    ├── design-decisions.md
    ├── prompt-injection.md
    └── demo-script.md
```

---

## 5. Architecture

### Per-ticket pipeline

```
ingest -> normalize -> mask PII -> retrieve similar corrections
       -> CLASSIFY (LLM call 1, few-shot from corrections) -> validate
       -> [skip drafting if Spam / ignore]
       -> retrieve KB chunks (hybrid) -> DRAFT (LLM call 2) -> validate + citation check
       -> escalation rules -> store + trace -> display
```

| Stage | Details |
|---|---|
| Ingest | Any `TicketSource` adapter yields a normalized `Ticket`; dedupe on `(workspace_id, external_id)` |
| Normalize | Strip HTML, quoted reply chains, signatures |
| Mask PII | Emails, phones, card-like numbers → placeholders before any model call. **Only masked text is stored** |
| Corrections | Top-k previously corrected tickets from the same workspace (embedding similarity) |
| Classify | Returns category, priority, sentiment, confidence, risk flags. Uses workspace priority rubric |
| Retrieve KB | Hybrid BM25 + vector, top-k chunks |
| Draft | Answer **only** from retrieved chunks; otherwise `no_grounded_answer: true` |
| Validate | Pydantic; one retry on invalid JSON, then mark `failed` for human |
| Citation check | `sources_used ⊆ retrieved_ids`; violation → flag + escalation reason |
| Escalation | **Deterministic rules** over model signals + text: keywords, min confidence, sentiment, risk flags, no grounding, citation violation. Returns a list of reasons |
| Store | Prediction, provider, model, prompt versions, latency, tokens, retrieved ids |

Processing is async: CSV ingest creates tickets with `status=new`, a background worker processes them under the rate limiter, the UI polls status.

### Component choices

| Layer | Choice | Reason |
|---|---|---|
| API | FastAPI | Pydantic validation, OpenAPI → generated TS types |
| DB | SQLite + SQLAlchemy | Zero setup; swap to Postgres later |
| Embeddings / search | fastembed + vectors in SQLite + BM25 (`rank-bm25`) | Free, no separate index to sync, small image |
| LLM | OpenAI-compatible client, free-tier fallback chain, Ollama local | No paid APIs; config-only switching |
| Frontend | Vite + React + TypeScript + Tailwind + TanStack Query + React Router | Product-looking UI, minimal deps, no state library |
| Serving | FastAPI serves the built React app | One container, one port, no CORS |
| Deploy | Docker on a free tier (HF Spaces Docker or Render) | `seed_demo.py` on startup handles ephemeral disks / cold starts |

### Frontend rules (keep it minimal)
- 4 pages, ~7 components, Tailwind only — no component kit unless a specific widget (e.g. table) costs more than a day to hand-roll
- API types generated, never hand-written (`make gen-types`)
- Demo mode banner: "Unaffiliated demo, synthetic data, free models"
- Paste box rate-limited server-side; seeded tickets show precomputed results so the demo never depends on live quota

### Security and safety
- Ticket text is **untrusted input**: delimited in prompts, output schema-validated, citations verified, never auto-sent
- Prompt-injection cases in `tests/fixtures/` and documented in `docs/prompt-injection.md`
- PII masked before model calls; raw text never stored
- No real customer data; public datasets and synthetic tickets only
- KB crawler respects robots.txt; vendor demos use no logos/branding and are labeled unaffiliated

---

## 6. Data model

| Table | Key fields |
|---|---|
| `workspaces` | id, name, config_path (YAML is source of truth; row mirrors it) |
| `tickets` | id, workspace_id, external_id (unique per workspace), source, subject, body_masked, language, status (new/processing/triaged/failed), created_at, embedding |
| `predictions` | id, ticket_id, is_current, category, priority, sentiment, confidence, risk_flags_json, needs_escalation, escalation_reasons_json, draft_reply, no_grounded_answer, sources_json, retrieved_ids_json, citation_ok, provider, model, classify_prompt_version, draft_prompt_version, latency_ms, tokens_in, tokens_out, error |
| `feedback` | id, prediction_id, is_correct, corrected_category, corrected_priority, edited_reply, reply_used, edit_distance, created_at |
| `kb_chunks` | id, workspace_id, source_url, title, text, content_hash, chunk_index, embedding, indexed_at |

### LLM output schemas (Pydantic)

```json
// Call 1 — Classification
{
  "category": "one of workspace categories",
  "priority": "low | medium | high | urgent",
  "sentiment": "positive | neutral | negative | angry",
  "confidence": 0.0,
  "risk_flags": ["legal | refund_dispute | security | churn_threat | injection_attempt"]
}

// Call 2 — Draft
{
  "draft_reply": "string | null",
  "no_grounded_answer": false,
  "sources_used": ["kb_chunk_id"]
}
```

Escalation is **not** a model output; `escalation.py` decides.

---

## 7. Workspace config (`workspace.yaml`)

```yaml
name: vendor_example
description: Unaffiliated demo built from public help-center content
categories:
  - Billing
  - Technical issue
  - Account / access
  - Integration / API
  - Feature request
  - General question
  - Sales lead
  - Spam / ignore
priority_rubric:
  urgent: service down for many users, security incident, data loss
  high: single user fully blocked, billing error, angry customer
  medium: degraded feature, workaround exists
  low: how-to question, feature request, feedback
tone:
  style: friendly, concise, professional
  sign_off: "Best regards,\nSupport Team"
escalation:
  always_escalate_keywords: [refund, chargeback, lawyer, legal, GDPR, data breach, cancel contract]
  escalate_on_risk_flags: [legal, refund_dispute, security]
  min_confidence: 0.6
  escalate_on_sentiment: [angry]
  escalate_if_no_grounding: true
  escalate_on_citation_violation: true
kb:
  sources:
    - type: url
      value: https://example.com/help
    - type: markdown_dir
      value: ./kb
  chunk_size: 500
  top_k: 4
corrections:
  top_k: 3
llm:                       # optional per-workspace override; defaults come from .env
  chain: [groq, cerebras, openrouter, ollama]
  model_overrides:
    groq: openai/gpt-oss-120b   # verify current model names before release
```

---

## 8. API endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/tickets/ingest/csv` | Upload CSV, enqueue batch |
| POST | `/api/tickets/ingest/text` | Paste a single ticket (rate-limited) |
| POST | `/api/webhooks/generic` | Receive JSON ticket from any system |
| POST | `/api/webhooks/zendesk` | Zendesk trigger/webhook payload |
| GET | `/api/tickets` | List with filters (category, priority, confidence, escalated, status) |
| GET | `/api/tickets/{id}` | Detail with current prediction and sources |
| POST | `/api/tickets/{id}/feedback` | Correct/wrong, corrected category/priority, edited reply, reply_used |
| POST | `/api/tickets/{id}/reprocess` | Re-run pipeline (new prediction, old one kept) |
| GET | `/api/metrics?workspace=` | Offline eval results + live agreement/acceptance/escalation |
| GET | `/api/workspaces` | List workspaces + KB status |
| POST | `/api/workspaces/{id}/reindex` | Rebuild KB chunks/embeddings (incremental by hash) |

All API routes under `/api`; `/` serves the React app.

---

## 9. Zendesk integration (first target)

| Item | Plan |
|---|---|
| Account | 14-day Support trial. If building the public sidebar app, rename subdomain with `d3v-` prefix and apply for a **sponsored account** (non-expiring, up to 5 agents; meant for Marketplace app developers, not for real support use) |
| Timing | Don't start the trial until Steps 1–4 work, so the 14 days are spent on integration, not core build |
| Inbound | Zendesk trigger → webhook → `/api/webhooks/zendesk` (on ticket create); polling via Tickets API as fallback |
| Write-back | Ticket update with `comment.public = false` → **internal note** containing category, priority, escalation reasons, draft, sources. Never a public reply |
| Tags | Optional: add `triagekit_<category>` / `triagekit_escalate` tags for views and routing |
| Sidebar app (stretch) | ZAF app in the ticket sidebar calling TriageKit API; reuses React components |
| Auth | API token in `.env`; webhook signature verification |

```python
class TicketSource(Protocol):
    def fetch(self) -> Iterable[Ticket]: ...
    def push_note(self, external_id: str, note: str) -> None: ...  # optional
```

---

## 10. Evaluation plan

| Metric | Method |
|---|---|
| Classification accuracy, macro-F1 | Labeled **test** split; baseline (fastembed + LR) vs LLM |
| Priority accuracy | Against hand labels using the rubric |
| Confusion matrix | Notebook, image in README |
| Grounded-draft rate | Citation check (all) + LLM-as-judge (different model) + manual check on ~50 |
| Hallucination check | Tickets whose answer is **not** in the KB → expect `no_grounded_answer` |
| Escalation precision / recall | Tickets labeled "must escalate" |
| Feedback gain | Corrections drawn **only from train split**, scored on test split; accuracy with vs without few-shot corrections |
| Prompt injection | Pass rate on injection fixture set |
| Latency and tokens | Per-ticket average from traces, per provider |

**Datasets:** public set (Bitext or Kaggle) mapped via `label_map.yaml` for the baseline; ~100 synthetic tickets per workspace, ~50 hand-verified, split 50/50 train/test. State this plainly in the README.

**Two different accuracy numbers, never mixed:** offline eval accuracy (labeled test set) vs live agreement rate (agent feedback in the app).

---

## 11. Build plan

### Step 1 — Data, baseline, eval harness
- [ ] Repo scaffold, Makefile, CI, `.env.example`
- [ ] Label set + priority rubric; load public dataset + `label_map.yaml`
- [ ] Baseline classifier (fastembed + logistic regression)
- [ ] `run_eval.py` → accuracy, macro-F1, confusion matrix, `results.json`
- [ ] Generate synthetic tickets (free model), hand-verify ~50, train/test split

### Step 2 — Structured LLM pipeline with escalation
- [ ] OpenAI-compatible client, fallback chain, rate limiter, cache
- [ ] Pydantic schemas, one retry on invalid JSON
- [ ] Classification prompt v1, iterate against eval
- [ ] PII masking, normalize, escalation rules engine
- [ ] Tests with mocked client, incl. prompt-injection fixtures

### Step 3 — KB ingestion and grounded drafts
- [ ] KB loader (URL crawl + markdown), chunking, embeddings in SQLite, BM25
- [ ] Draft prompt v1 with no-answer path; citation check
- [ ] Grounding, hallucination, judge evals in `run_eval.py`

### Step 4 — API, React dashboard, feedback, metrics
- [ ] FastAPI routes + background processing + status
- [ ] Vite/React scaffold, generated types, layout shell
- [ ] Inbox, Ticket Detail, Workspace (ingest + reindex), Metrics
- [ ] Feedback stored and retrieved as few-shot; feedback-gain eval

### Step 5 — Deploy, video, README
- [ ] Multi-stage Dockerfile, `seed_demo.py` with precomputed results, free-tier deploy
- [ ] Architecture diagram, `design-decisions.md`
- [ ] README with results table above the fold
- [ ] 90-second video

### Step 6 — Zendesk
- [ ] Start trial (+ sponsored account request if building the sidebar app)
- [ ] Webhook inbound, internal-note write-back, tags
- [ ] `vendor_zendesk` workspace from Zendesk's public help center
- [ ] Optional ZAF sidebar app; short Zendesk demo clip

### MVP cut line
Steps 1–4. Protect time for grounding and the metrics page before integration.

---

## 12. README outline

1. One-line pitch and live demo link
2. Results table (accuracy, macro-F1, grounded rate, escalation recall, tokens/latency per ticket, $0 model cost)
3. 90-second demo GIF or video
4. Architecture diagram
5. Features
6. Quickstart (Docker, `.env` with free keys, seed demo)
7. How to onboard a new workspace
8. Evaluation method and honest limitations (synthetic data, benchmark size, free-tier variability)
9. Design decisions and tradeoffs
10. Safety: PII masking, prompt injection, human-in-the-loop
11. Roadmap

---

## 13. Demo video script (90 seconds)

| Time | Scene |
|---|---|
| 0:00 | Problem in one sentence; show an unsorted inbox |
| 0:10 | Upload tickets; show triage result (category, priority, sentiment) |
| 0:30 | Open a ticket: grounded draft with source snippet beside it |
| 0:45 | Escalated ticket (angry or legal) with reasons |
| 0:55 | Correct a category and edit a draft |
| 1:10 | Metrics page: offline accuracy vs baseline, feedback gain |
| 1:20 | Same ticket arriving in Zendesk, internal note written back |
| 1:25 | Repo link and headline metric |

---

## 14. Outreach package

- **Message (3–4 lines):** one observation about the vendor's product or help center, demo link or clip, one headline metric, a clear ask
- **Label every vendor demo** as an unaffiliated project built from public information
- **Resume bullets (fill with real numbers):**
  - Built a helpdesk-agnostic ticket triage and agent-assist engine (FastAPI, React, RAG, open-weight LLMs on free tiers) with grounded replies and rule-based human escalation, integrated with Zendesk
  - Achieved X% classification accuracy / Y macro-F1 on N verified tickets, vs Z% for an embeddings baseline
  - Implemented a feedback loop that raised accuracy by X points using retrieved corrections, with per-ticket tracing of prompt version, provider, latency, and tokens

---

## 15. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Free-tier rate limits, quota caps, downtime | Fallback chain, cache, rate limiter, Ollama for bulk eval, precomputed demo data |
| Free models removed or renamed (e.g. Llama 3.3 70B left Groq self-serve, Aug 2026) | Model names only in config; check before each release; eval rerun on switch |
| Free tiers using prompts for training | Only synthetic/public data |
| Hallucinated policies | Grounding-only drafts, citation check, no-answer path, hallucination eval |
| Prompt injection via ticket text | Delimiting, schema validation, citation check, no auto-send, tests |
| Zendesk trial expiring | Start trial only at Step 6; sponsored account if building sidebar app; record demo clip early |
| Overclaiming results | Report dataset size, synthetic data, separate offline vs live metrics |
| React scope creep | 4 pages, Tailwind only, generated types; metrics and grounding come first |
| Free hosting cold starts / ephemeral disk | Seed on startup, precomputed results, note cold start in README |
