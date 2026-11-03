# Design decisions

Why TriageKit is built the way it is, and what each choice cost. Numbers refer to the
48-ticket test split of the synthetic `demo_generic` workspace unless stated otherwise.

## Two LLM calls per ticket, not one

Classification and drafting are separate calls. The drafter needs the category to retrieve
the right articles (prepending it to the search query raised retrieval recall@4 from 0.917 to
1.0 on the train split), spam skips drafting entirely, and each call has a small, strict
output schema that is easy to validate. Cost: about 1,730 tokens per ticket instead of ~1,200.

## Escalation is rules, never a model output

The model reports signals (confidence, sentiment, risk flags); `app/core/escalation.py`
decides, and lists every rule that fired. A prompt injection can fool the classifier, but it
cannot switch off the keyword rule (covered by tests). Result: risk escalation precision and
recall of 1.0 / 1.0. Escalating every "no grounded answer" ticket drops all-rules precision to
0.33; that is deliberate (a human must write those replies), so the two are reported separately.

## Grounded drafts with an explicit "no answer" path

The drafter sees only retrieved chunks, must cite them, and returns `no_grounded_answer` when
they don't cover the question. On unanswerable tickets it declined 90% of the time. The
`draft.v2` prompt added "missing information is not a no" after the model invented a policy
("trials can't be extended") on the train split. The citation check only proves cited ids were
retrieved; it cannot catch a false sentence attached to a real source.

## Checking faithfulness with an LLM judge, and checking the judge

`eval/run_judge_eval.py` asks a judge from a different model family than the drafter
(`qwen/qwen3.8-27b` on Groq; the drafter is gpt-oss) to list every factual claim in a draft and
label it supported, unsupported or contradicted, using only the sources the draft cites. A
same-family judge would tend to share the drafter's blind spots. On the 30 grounded test
drafts, 95% of claims were supported and 80% of drafts had no flag.

A judge's numbers mean little until the judge is tested, so it was checked two ways:

- **Planted errors.** A false sentence (wrong number, reversed policy, invented feature) was
  inserted into 12 drafts per split. The prompt was developed on the train set (where it also
  found two real errors by the local 4B drafter that nobody had noticed); the test plants were
  written before the judge saw any test output. It caught 12 of 12 on both.
- **Human spot-check** of every claim it flagged on the real test drafts: 4 of 7 confirmed.
  The three false alarms show its bias: it treats a fact as unsupported when it is true in
  the knowledge base but in a section the draft didn't cite, and when the draft applies a cited
  policy to a date from the ticket.

So the judge is a good net (no planted error got through) with mediocre precision. It was not
re-tuned on the test labels. The next version should see the ticket's own facts and separate
"true but cited from the wrong section" from "not in the knowledge base", tuned on train.

## Hybrid retrieval with reciprocal rank fusion

BM25 catches exact product terms ("429", "QuickBooks", "2FA"); embeddings catch paraphrases.
RRF merges the two rankings without normalising incompatible scores. Embeddings run locally
(fastembed, ONNX, no torch) and live in SQLite next to the chunks: no separate vector index to
keep in sync, and brute-force cosine is instant at help-center scale.

## Free models with a fallback chain

One OpenAI-compatible client, providers in config: Groq → Cerebras → OpenRouter → Ollama.
On 429/5xx/timeouts the SDK retries with backoff, then the next provider answers. Two failure
modes needed special handling: empty responses (transient on a memory-starved local Ollama;
retried once on the same provider) and Groq's 400 `json_validate_failed` (a model error, not an
outage; retried once without JSON mode). A response cache keyed on (model, prompt version,
prompt hash) makes eval reruns and the demo free and repeatable.

## PII masked before storage and model calls

Emails, Luhn-valid card numbers and formatted phone numbers become placeholders at ingest, so
raw text is never stored or sent to a provider. Unformatted local phone numbers (e.g. 10 bare
digits) are deliberately not masked, to avoid destroying order and ticket ids.

## Feedback loop: measured, not assumed

Agent corrections are retrieved by similarity and used as few-shot examples. Simulated with
train-split labels only (no leakage), it moved category ±0, sentiment +6.2 points and priority
**−10.4 points**: neighbours share a topic, not a severity, and the model copied their priority.
`classify.v2` adds a note, sent only when examples are present, that they show how this team
applies the labels and that priority must come from the new ticket's own impact. Tuned on the
train split with leave-one-out examples, it moved priority from −2.1 to +6.2 points; on the
test split, run once, it narrowed the loss from −10.4 to −6.2 points (category −2.1, sentiment
+6.2 unchanged). That is a partial fix, and at 48 tickets it is within noise. v2 is the default
because it is never worse than v1 on priority. Without examples the prompt is byte-identical
to v1 and recorded as v1, so zero-shot behaviour and results are untouched. The feature stays
(configurable per workspace with `corrections.top_k`), and the remaining loss is reported.

## Zendesk: internal notes only, and no blind retries

TriageKit never answers a customer. The Zendesk write-back is an internal note (`public:
false`) plus optional `triagekit_*` tags, so an agent always decides what is sent, and views
or routing rules can key on the tags. Three details matter more than they look:

- **Signed webhooks.** Each request is checked against the webhook's HMAC-SHA256 signature
  (constant-time compare) before anything is stored; unsigned or stale-secret requests get 401.
- **Duplicates.** Zendesk retries a webhook that times out, and a cold free instance can take
  longer than its timeout. Tickets are stored under `zendesk-<id>`, so a retry is a no-op.
- **Retries only on 429.** Adding a comment is not idempotent: after a 5xx or a timeout the
  note may already be on the ticket, and a duplicate note is worse than a missing one (the
  prediction is still in TriageKit). Rate limits are safe to retry, with `Retry-After` honoured.

The write-back hangs off a listener hook on the processing service rather than inside the
pipeline, so other helpdesks can be added the same way without touching triage code.

## Crawl public help centers, don't redistribute them

The `vendor_zendesk` workspace uses Zendesk's real help center (441 articles) to show
retrieval at a realistic scale. Its public Help Center API is used instead of scraping HTML:
stable structure, explicit draft and audience flags (restricted articles are skipped), and no
navigation chrome. The crawler reads robots.txt before every request, waits between requests
and identifies itself with a contact URL. The crawled Markdown is not committed (it is
Zendesk's content); the Docker build crawls it fresh, and the demo shows each retrieved section
with its source article's URL.

## Embedding batch size 1 on CPU

fastembed pads every batch to its longest text. Help-center chunks vary from a dozen words to
400, so large batches spent most of their compute on padding. Measured on the 1,155 Zendesk
chunks with 2 threads: batch 64 ran at 4.2 chunks/s with a 1.25 GB peak, batch 1 at 20.8
chunks/s with 241 MB. Batch 1 is now the default (`EMBED_BATCH`), and the vector cache is saved
every 64 texts, so an interrupted reindex resumes instead of starting over. Indexing the full
Zendesk KB went from about 11 minutes to under a minute.

## Evaluation discipline

- Prompts and retrieval were tuned on the train split; the test split was run once per
  reported number.
- Offline accuracy (labeled test set) and live agreement (agent feedback in the app) are
  separate numbers and never mixed.
- The public Bitext benchmark scores ~1.0 for every model because templated text repeats
  across splits, so it is a pipeline sanity check only.

## Deliberately simple infrastructure

SQLite, one worker thread, one container serving API and UI, no auth. Free hosts have
ephemeral disks, cold starts and a tenth of a CPU, so all the heavy work happens in the Docker
build: crawling, indexing both knowledge bases and seeding precomputed predictions. A fresh
container finds every chunk unchanged and is healthy in about 50 s (132 s when it seeded at
startup), and the demo never depends on live quota. Swapping SQLite for Postgres is a connection-string
change (SQLAlchemy); the worker would move to a proper queue for real multi-tenant load.
