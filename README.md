# TriageKit

A helpdesk-agnostic triage and agent-assist engine. It classifies support tickets, scores
priority and sentiment, drafts replies **grounded in your help center with cited sources**,
escalates risky tickets to a human with visible reasons, and learns from agent corrections.
It runs entirely on free open models, and plugs into Zendesk as an internal-note copilot.

**Live demo: [triagekit.onrender.com](https://triagekit.onrender.com)** (free instance: the first
visit after 15 idle minutes takes about a minute to wake up).

> Unaffiliated portfolio project. Synthetic and public data only; no real customer data.

## Results

Synthetic "Acme Scheduler" workspace, **48 held-out test tickets** (48 more used for training
and tuning), labels hand-verified. Model: `openai/gpt-oss-120b` on Groq's free tier.

**Classification** (accuracy / macro-F1)

| | Category | Priority | Sentiment |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 0.250 / 0.236 | 0.458 / 0.216 | 0.667 / 0.200 |
| Embeddings (bge-small) + logistic regression | 0.417 / 0.388 | 0.583 / 0.406 | 0.646 / 0.359 |
| **LLM, zero-shot (classify.v1)** | **0.833 / 0.830** | **0.729 / 0.624** | **0.771 / 0.611** |
| LLM, local `qwen3.5:4b` via Ollama | 0.667 / 0.629 | 0.708 / 0.638 | 0.875 / 0.697 |

**Grounded drafts and escalation**

| Metric | Result |
|---|---:|
| Retrieval: expected article in top 4 (hybrid BM25 + embeddings) | 0.969 |
| Answerable tickets with a grounded draft (right article cited: 1.000) | 0.906 |
| Unanswerable tickets where the drafter declined instead of guessing | 0.900 |
| Drafts citing only retrieved sources | 1.000 |
| Risk escalation precision / recall (refunds, legal, security, anger…) | 1.000 / 1.000 |
| Tokens per ticket (classify + draft) | ~1,730, **$0** on free tiers |

**Draft faithfulness** (LLM-as-judge: `qwen/qwen3.8-27b`, a different model family from the
drafter, labels every factual claim in the 30 grounded test drafts against the cited sources)

| Metric | Result |
|---|---:|
| Claims supported by their cited sources | 0.951 (135 of 142) |
| Drafts with no flagged claim | 0.800 |
| Planted false sentences caught (wrong numbers, reversed policies, invented features) | **12 / 12** |
| Judge flags confirmed by a human spot-check | 4 / 7 |

The judge never missed a planted error (24 of 24 across train and test), but it is stricter
than a human reader: its three false alarms were claims that are true in the knowledge base
but not in the section the draft cited, or that apply a cited policy to a date from the ticket.
Human-confirmed, 4 of 30 test drafts contain an unsupported claim (for example "10 backup
codes", a number no source gives).

**Feedback loop** (k=3 similar corrections as few-shot examples, drawn from the train split
only), change versus zero-shot on the test split:

| Prompt | Category | Priority | Sentiment |
|---|---:|---:|---:|
| classify.v1 | ±0 | −10.4 pts | +6.2 pts |
| **classify.v2** (examples show labeling style; never copy their priority) | −2.1 pts | **−6.2 pts** | +6.2 pts |

Retrieved by topic, corrections carried their priority into tickets of different severity.
`classify.v2`, tuned on the train split (where it turned priority from −2.1 to +6.2 pts),
narrowed the test loss from five tickets to three but did not remove it. At 48 tickets, one
ticket is 2 points, so these deltas are within noise; they are reported as measured.

Full numbers: [`eval/results/results.md`](eval/results/results.md).

## How it works

```mermaid
flowchart LR
    A[CSV / paste / webhook<br/>Zendesk trigger] --> B[Normalize<br/>strip HTML, quotes, signatures]
    B --> C[Mask PII<br/>only masked text is stored]
    C --> D[Classify<br/>LLM call 1 + similar corrections]
    D -->|Spam| H
    D --> E[Hybrid KB search<br/>BM25 + vectors, RRF]
    E --> F[Draft<br/>LLM call 2, sources only]
    F --> G[Citation check]
    G --> H[Escalation rules<br/>deterministic, with reasons]
    H --> I[(SQLite<br/>prediction + trace)]
    I --> J[React UI: inbox, ticket, metrics]
    J -->|agent feedback| D
    I --> Z[Zendesk<br/>internal note + tags]
```

- **Two LLM calls per ticket**: classify (category, priority, sentiment, confidence, risk flags),
  then draft from retrieved help-center chunks. Outputs are schema-validated with one retry.
- **Escalation is never a model output.** A rules engine combines keywords, risk flags,
  confidence, sentiment, missing grounding and citation violations, and lists every reason.
- **Grounding**: the drafter may only use retrieved chunks, must cite them, and returns
  `no_grounded_answer` when the knowledge base doesn't cover the question.
- **Free-model fallback chain**: Groq → Cerebras → OpenRouter → local Ollama through one
  OpenAI-compatible client, with rate limiting, retries and a response cache.
- **Safety**: ticket text is treated as untrusted (delimited, validated, never auto-sent);
  prompt-injection cases are covered by tests; PII is masked before any model call or storage.
- **Config-driven workspaces**: categories, priority rubric, tone, escalation rules and KB per
  vendor in [`workspace.yaml`](workspaces/demo_generic/workspace.yaml).

## Workspaces in the demo

| Workspace | Knowledge base | Tickets |
|---|---|---|
| `demo_generic` (fictional "Acme Scheduler") | 19 hand-written articles | 96 synthetic, labeled; the benchmark above |
| `vendor_zendesk` | 441 public articles from support.zendesk.com, 1,155 chunks | 20 synthetic, unlabeled |

The Zendesk knowledge base is crawled from the public Help Center API by
[`scripts/crawl_kb.py`](scripts/crawl_kb.py), which checks robots.txt on every request and
waits between requests. The articles are not committed to this repo (they belong to Zendesk);
the Docker build crawls them fresh. A plain website works too (`type: url` in
`workspace.yaml`): the crawler stays on the start URL's host and path.

## Zendesk integration

A Zendesk trigger posts each new ticket to `POST /api/webhooks/zendesk`. TriageKit triages it
and writes the result back as an **internal note**, never a public reply, plus optional tags
(`triagekit_billing_plans`, `triagekit_priority_high`, `triagekit_escalate`) for views and
routing. The note shows the category, priority, escalation reasons, the suggested reply and
its cited article links, so the agent decides what to send.

- Requests are verified with the webhook's HMAC signature; Zendesk's retries are deduplicated
  by ticket id.
- Only masked text is stored. If the trigger sends no body, the ticket is fetched by API.
- Write-back retries only on rate limits: a timed-out comment may already have been posted,
  and a second copy is worse than a missing note.

Setup takes about 15 minutes on a free trial: [docs/zendesk-setup.md](docs/zendesk-setup.md).

## Quickstart

**Docker** (one container serves the API and the UI):

```bash
cp .env.example .env          # add a free GROQ_API_KEY (console.groq.com)
docker compose up --build     # http://localhost:8000
```

The demo opens with 48 pre-triaged tickets (seeded from
[`seed/predictions.json`](workspaces/demo_generic/seed/predictions.json)), so it works without a
key. New tickets need at least one provider key, or a local Ollama.

**Deploy free on Render**: [`render.yaml`](render.yaml) defines a free Docker web service.
In the Render dashboard choose **New → Blueprint**, pick this repo, and paste a `GROQ_API_KEY`
when prompted. Free instances sleep after 15 minutes idle, so the first visit takes about a
minute. The Docker build crawls the Zendesk help center (robots.txt honoured), indexes both
knowledge bases and seeds the demo tickets, so a fresh container never embeds at startup
(about 50 s to healthy at Render's 0.1 CPU; 512 MB is enough, it peaks at ~355 MB).

**Local development** (Windows PowerShell; `make` targets exist for macOS/Linux):

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -m "not slow"                                   # ~220 tests, no network
python -m scripts.ingest_kb --workspace demo_generic   # index the help-center articles
python -m scripts.crawl_kb --workspace vendor_zendesk  # crawl + index Zendesk's (~1 min)
cd frontend; npm install --include=dev; npm run build; cd ..
python -m uvicorn app.main:app --port 8000             # http://localhost:8000
```

For UI work, run `npm run dev` in `frontend/` (port 5173, proxies `/api` to 8000).

## Reproducing the evaluation

```powershell
python -m eval.run_eval --dataset eval/datasets/synthetic_labeled/demo_generic.csv --workspace demo_generic --predictor embed
$env:LLM_CHAIN='groq'
python -m eval.run_eval --dataset eval/datasets/synthetic_labeled/demo_generic.csv --workspace demo_generic --predictor llm
python -m eval.run_draft_eval --workspace demo_generic       # retrieval, grounding, escalation
python -m eval.run_feedback_eval --workspace demo_generic    # with vs without corrections
```

LLM responses are cached by (model, prompt version, prompt hash), so reruns are free and
repeatable. Prompts were tuned on the train split only; the test split was run once per
reported number.

## Onboarding a new workspace

1. Copy `workspaces/_template` to `workspaces/<name>` and edit `workspace.yaml`.
2. Point the KB at your help center: Markdown files in `workspaces/<name>/kb/` (`##` sections
   become chunks), a website (`type: url`), or a Zendesk Help Center
   (`type: zendesk_help_center`, optionally limited to `section_ids`).
3. For remote sources, crawl with `python -m scripts.crawl_kb --workspace <name>`; for local
   files, index with `python -m scripts.ingest_kb --workspace <name>` or the **Reindex** button.

## Limitations

- **Small, synthetic benchmark**: 96 LLM-drafted tickets, hand-verified, 48 in the test split.
  Differences of a few points are within noise. KB answerability labels were written by the
  author.
- The public Bitext set scores ~1.0 for every model because its templated text repeats across
  splits; it is used only as a pipeline sanity check.
- The citation check proves a draft cites retrieved sources, not that every sentence is
  supported by them; the LLM-as-judge eval covers that offline, but drafts are not judged
  live (it would add a third LLM call per ticket). The judge itself was checked on 24 planted
  errors and 7 human-reviewed flags, a small sample.
- `vendor_zendesk` has no labeled tickets, so it demonstrates retrieval over a real help
  center at scale but adds no accuracy numbers.
- The Zendesk adapter is tested against a mocked Zendesk API (signature, retries, note format,
  rate limits); it has not yet been run against a live Zendesk account.
- Free tiers change models and limits; model names live only in config and were verified on
  2026-10-31.
- No auth, single-process worker, SQLite: built as a demo, not a multi-tenant service.

## Project layout

```
app/          FastAPI app: api/, core/ (pipeline, classifier, drafter, retrieval, escalation,
              pii, corrections, processing), llm/ (client, fallback, cache), db/,
              ingestion/ (KB loader, robots-aware crawler, Zendesk client and write-back)
frontend/     Vite + React + TypeScript + Tailwind + TanStack Query (4 pages)
eval/         datasets, baselines, run_eval / run_draft_eval / run_feedback_eval, results
workspaces/   per-vendor config, KB articles, demo tickets, seed data
scripts/      KB crawling and indexing, demo seeding, OpenAPI export, dataset preparation
docs/         design decisions, Zendesk setup
tests/        pytest suite with mocked LLM providers and prompt-injection fixtures
```

See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for the full plan and design decisions.

## License

MIT
