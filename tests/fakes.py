"""Fakes for tests: OpenAI-compatible clients and a bag-of-words embedder. No network."""

from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace

import httpx
import numpy as np
import openai

from app.config import ProviderConfig

_REQ = httpx.Request("POST", "http://fake.local/v1/chat/completions")


def completion(text: str | None, tokens_in: int = 100, tokens_out: int = 20) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=tokens_in, completion_tokens=tokens_out),
    )


def rate_limited() -> openai.RateLimitError:
    return openai.RateLimitError(
        "rate limited", response=httpx.Response(429, request=_REQ), body=None
    )


def server_error() -> openai.InternalServerError:
    return openai.InternalServerError("boom", response=httpx.Response(500, request=_REQ), body=None)


def json_rejected() -> openai.BadRequestError:
    """Groq's 400 when the model output fails its JSON-mode validation."""
    return openai.BadRequestError(
        "Failed to generate JSON. Please adjust your prompt.",
        response=httpx.Response(400, request=_REQ),
        body={"code": "json_validate_failed"},
    )


def bad_request() -> openai.BadRequestError:
    return openai.BadRequestError(
        "model not found", response=httpx.Response(400, request=_REQ), body=None
    )


def timeout() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=_REQ)


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=_REQ)


class FakeProvider:
    """Plays back scripted outcomes (completions or exceptions) and records requests.

    `outcomes` is a list consumed in order, or a callable(request_kwargs) -> outcome.
    """

    def __init__(self, outcomes) -> None:
        self.responder = outcomes if callable(outcomes) else None
        self.outcomes = [] if callable(outcomes) else list(outcomes)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.responder is not None:
            out = self.responder(kwargs)
        elif not self.outcomes:
            raise AssertionError("FakeProvider called more times than scripted")
        else:
            out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return completion(out) if isinstance(out, str) or out is None else out


def provider(name: str, **kw) -> ProviderConfig:
    return ProviderConfig(
        name=name, base_url=f"http://{name}.local/v1", model=f"{name}-model", api_key_env=None,
        rpm=60_000, **kw,
    )


def factory(fakes: dict[str, FakeProvider]):
    return lambda p: fakes[p.name]


class HashEmbedder:
    """Deterministic bag-of-words vectors via feature hashing: similar words, similar vectors."""

    def __init__(self, dim: int = 256, model_name: str = "fake-hash") -> None:
        self.dim = dim
        self.model_name = model_name
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        return out
