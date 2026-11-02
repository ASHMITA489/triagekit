"""One OpenAI-compatible client over a chain of free providers.

Each provider gets SDK-level retries with backoff (429/5xx/timeouts). If a provider still
fails, or returns an empty answer, the next one in the chain is tried and the failure is
logged. Responses are cached per (model, prompt_version, prompt_hash).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import openai

from app.config import (
    LLM_CACHE_ENABLED,
    LLM_CACHE_PATH,
    LLM_MAX_RETRIES,
    LLM_TIMEOUT_S,
    ProviderConfig,
    resolve_chain,
)
from app.llm.cache import ResponseCache, prompt_hash
from app.llm.ratelimit import RateLimiter
from app.workspace import WorkspaceConfig

log = logging.getLogger(__name__)

Message = dict[str, str]

EMPTY_RESPONSE_ATTEMPTS = 2  # per provider, before falling back to the next one


class AllProvidersFailed(RuntimeError):
    def __init__(self, errors: list[str]) -> None:
        super().__init__("all LLM providers failed: " + "; ".join(errors))
        self.errors = errors


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    prompt_version: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    cached: bool = False
    fallback_errors: list[str] = field(default_factory=list)


def _is_json_mode_rejection(e: openai.BadRequestError) -> bool:
    """Groq returns 400 json_validate_failed when the model's output isn't valid JSON."""
    return getattr(e, "code", None) == "json_validate_failed" or "generate JSON" in e.message


def _openai_factory(p: ProviderConfig) -> Any:
    return openai.OpenAI(
        base_url=p.base_url, api_key=p.api_key, timeout=LLM_TIMEOUT_S, max_retries=LLM_MAX_RETRIES
    )


class LLMClient:
    def __init__(
        self,
        providers: list[ProviderConfig],
        cache: ResponseCache | None = None,
        client_factory: Callable[[ProviderConfig], Any] = _openai_factory,
    ) -> None:
        if not providers:
            raise ValueError("no LLM providers configured; set GROQ_API_KEY (see .env.example)")
        self.providers = providers
        self.cache = cache
        self._factory = client_factory
        self._clients: dict[str, Any] = {}
        self._limiters = {p.name: RateLimiter(p.rpm, p.max_concurrency) for p in providers}

    def _client(self, p: ProviderConfig) -> Any:
        if p.name not in self._clients:
            self._clients[p.name] = self._factory(p)
        return self._clients[p.name]

    @staticmethod
    def _hash(p: ProviderConfig, request: dict[str, Any]) -> str:
        return prompt_hash({**request, "reasoning_effort": p.reasoning_effort})

    def complete(
        self,
        messages: list[Message],
        *,
        prompt_version: str,
        temperature: float = 0.0,
        json_mode: bool = True,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        request = {
            "messages": messages,
            "temperature": temperature,
            "json_mode": json_mode,
            "max_tokens": max_tokens,
        }
        if self.cache is not None:
            for p in self.providers:
                hit = self.cache.get(p.model, prompt_version, self._hash(p, request))
                if hit is not None:
                    return LLMResponse(
                        text=hit["text"],
                        provider=hit["provider"],
                        model=p.model,
                        prompt_version=prompt_version,
                        tokens_in=hit.get("tokens_in", 0),
                        tokens_out=hit.get("tokens_out", 0),
                        cached=True,
                    )

        errors: list[str] = []
        for p in self.providers:
            kwargs: dict[str, Any] = {
                "model": p.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            if p.reasoning_effort:
                kwargs["reasoning_effort"] = p.reasoning_effort
            text = None
            for _ in range(EMPTY_RESPONSE_ATTEMPTS):  # empty answers are usually transient
                t0 = time.perf_counter()
                try:
                    with self._limiters[p.name].slot():
                        resp = self._client(p).chat.completions.create(**kwargs)
                except openai.BadRequestError as e:
                    if "response_format" in kwargs and _is_json_mode_rejection(e):
                        # The model's output failed the provider's JSON check: a model error,
                        # not an outage. Retry here without JSON mode; we parse leniently.
                        log.warning("LLM provider %s rejected its own JSON, retrying", p.name)
                        kwargs.pop("response_format")
                        continue
                    errors.append(f"{p.name}: BadRequestError 400")
                    log.warning("LLM provider %s failed (%.300s), trying next", p.name, e.message)
                    break
                except openai.APIError as e:
                    status = getattr(e, "status_code", None)
                    errors.append(f"{p.name}: {type(e).__name__}{f' {status}' if status else ''}")
                    log.warning(
                        "LLM provider %s failed (%s: %.300s), trying next",
                        p.name, errors[-1], getattr(e, "message", str(e)),
                    )
                    break
                latency_ms = int(1000 * (time.perf_counter() - t0))
                text = resp.choices[0].message.content if resp.choices else None
                if text and text.strip():
                    break
                log.warning("LLM provider %s returned an empty response", p.name)
                text = None
            else:
                errors.append(f"{p.name}: empty response")
            if text is None:
                continue
            usage = getattr(resp, "usage", None)
            out = LLMResponse(
                text=text,
                provider=p.name,
                model=p.model,
                prompt_version=prompt_version,
                tokens_in=getattr(usage, "prompt_tokens", 0) or 0,
                tokens_out=getattr(usage, "completion_tokens", 0) or 0,
                latency_ms=latency_ms,
                fallback_errors=errors,
            )
            if self.cache is not None:
                self.cache.set(
                    p.model,
                    prompt_version,
                    self._hash(p, request),
                    p.name,
                    {"text": text, "tokens_in": out.tokens_in, "tokens_out": out.tokens_out},
                )
            log.info("LLM answered by %s/%s in %d ms", p.name, p.model, latency_ms)
            return out
        raise AllProvidersFailed(errors)


def build_client(workspace: WorkspaceConfig | None = None) -> LLMClient:
    chain = workspace.llm.chain if workspace else None
    overrides = workspace.llm.model_overrides if workspace else None
    cache = ResponseCache(LLM_CACHE_PATH) if LLM_CACHE_ENABLED else None
    return LLMClient(resolve_chain(chain, overrides), cache=cache)
