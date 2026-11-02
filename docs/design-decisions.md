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
retrieved; it cannot catch a false sentence attached to a real source. An LLM-as-judge eval
with a different model is the planned fix.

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
The feature stays (it is configurable per workspace with `corrections.top_k`), the negative
result is reported, and a prompt that separates labeling style from this ticket's severity is
the next experiment, to be tuned on the train split.

## Evaluation discipline

- Prompts and retrieval were tuned on the train split; the test split was run once per
  reported number.
- Offline accuracy (labeled test set) and live agreement (agent feedback in the app) are
  separate numbers and never mixed.
- The public Bitext benchmark scores ~1.0 for every model because templated text repeats
  across splits, so it is a pipeline sanity check only.

## Deliberately simple infrastructure

SQLite, one worker thread, one container serving API and UI, no auth. Free hosts have
ephemeral disks and cold starts, so the container seeds precomputed predictions on start and
the demo never depends on live quota. Swapping SQLite for Postgres is a connection-string
change (SQLAlchemy); the worker would move to a proper queue for real multi-tenant load.
