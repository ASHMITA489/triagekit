"""Predictors evaluated by run_eval.py.

Baselines are trained on the train split. LLM predictors (Step 2) implement the same
interface; their fit() just stores few-shot examples.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.workspace import WorkspaceConfig


class Predictor(Protocol):
    name: str

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> None: ...

    def predict(self, texts: Sequence[str]) -> list[str]: ...


class TfidfLRBaseline:
    """Classic bag-of-words baseline. No downloads, runs anywhere."""

    name = "tfidf"

    def __init__(self) -> None:
        self.model = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                ("lr", LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced")),
            ]
        )

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> None:
        self.model.fit(list(texts), list(labels))

    def predict(self, texts: Sequence[str]) -> list[str]:
        return list(self.model.predict(list(texts)))


class EmbeddingLRBaseline:
    """Sentence embeddings (local fastembed model) + logistic regression."""

    name = "embed"

    def __init__(self, model_name: str | None = None) -> None:
        from app.embeddings.embedder import DEFAULT_MODEL, Embedder

        self.embedder = Embedder(model_name or DEFAULT_MODEL)
        self.clf = LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> None:
        self.clf.fit(self.embedder.embed(texts), list(labels))

    def predict(self, texts: Sequence[str]) -> list[str]:
        return list(self.clf.predict(self.embedder.embed(texts)))


FAILED_LABEL = "__failed__"


class LLMPredictor:
    """Zero-shot LLM classifier (classify prompt) over normalized, PII-masked text.

    One call yields all targets; per-target instances share the response cache, so only the
    first target costs real calls. fit() is a no-op until few-shot corrections are added
    (drawn from the train split only, to avoid leakage). Failed tickets get FAILED_LABEL.
    """

    name = "llm"

    def __init__(self, workspace: WorkspaceConfig, target: str = "category", client=None):
        from app.llm.client import build_client

        self.workspace = workspace
        self.target = target
        self.client = client or build_client(workspace)
        self.usage: dict = {}

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> None:
        pass

    def predict(self, texts: Sequence[str]) -> list[str]:
        from app.core.classifier import classify
        from app.core.pii import mask_pii
        from app.ingestion.normalize import normalize_text

        preds: list[str] = []
        providers: Counter[str] = Counter()
        failed = cached = tokens_in = tokens_out = latency_ms = calls = 0
        for text in texts:
            masked = mask_pii(normalize_text(text)).text
            result = classify(self.client, self.workspace, "", masked)
            for r in result.responses:
                providers[r.provider] += 1
                cached += r.cached
            calls += len(result.responses)
            tokens_in += result.tokens_in
            tokens_out += result.tokens_out
            latency_ms += result.latency_ms
            if result.value is None:
                failed += 1
                preds.append(FAILED_LABEL)
            else:
                preds.append(getattr(result.value, self.target))
        n = max(len(texts), 1)
        self.usage = {
            "tickets": len(texts),
            "failed": failed,
            "calls": calls,
            "cached_calls": cached,
            "providers": dict(providers),
            "tokens_in_per_ticket": round(tokens_in / n, 1),
            "tokens_out_per_ticket": round(tokens_out / n, 1),
            "uncached_latency_ms_per_ticket": round(latency_ms / n, 1),
        }
        return preds


PREDICTORS = {"tfidf": TfidfLRBaseline, "embed": EmbeddingLRBaseline, "llm": LLMPredictor}


def get_predictor(
    name: str, workspace: WorkspaceConfig | None = None, target: str = "category"
) -> Predictor:
    if name not in PREDICTORS:
        raise ValueError(f"unknown predictor '{name}', choose from {sorted(PREDICTORS)}")
    if name == "llm":
        if workspace is None:
            raise ValueError("the llm predictor needs --workspace (prompt uses its categories)")
        return LLMPredictor(workspace, target)
    return PREDICTORS[name]()
