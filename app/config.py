"""Settings from .env and the free-model provider chain.

Model names live only here (overridable per env var or per workspace). Verify them before
each release; last checked 2026-10-31: groq and openrouter verified via their /models
endpoints, cerebras unverified (no key yet).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

from dotenv import load_dotenv

from app.paths import CACHE_DIR, ROOT

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str | None  # None: no key needed (local)
    rpm: int = 30
    max_concurrency: int = 2
    reasoning_effort: str | None = None  # only for reasoning models (gpt-oss)

    @property
    def api_key(self) -> str | None:
        if self.api_key_env is None:
            return "unused"
        return os.getenv(self.api_key_env) or None


DEFAULT_PROVIDERS: dict[str, ProviderConfig] = {
    "groq": ProviderConfig(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        api_key_env="GROQ_API_KEY",
        rpm=30,
        reasoning_effort="low",
    ),
    "cerebras": ProviderConfig(
        name="cerebras",
        base_url="https://api.cerebras.ai/v1",
        model="gpt-oss-120b",
        api_key_env="CEREBRAS_API_KEY",
        rpm=30,
        reasoning_effort="low",
    ),
    "openrouter": ProviderConfig(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="google/gemma-4-31b-it:free",
        api_key_env="OPENROUTER_API_KEY",
        rpm=20,
    ),
    "ollama": ProviderConfig(
        name="ollama",
        base_url="http://localhost:11434/v1",
        model="qwen3.5:4b",  # fits a 6 GB GPU; gpt-oss:20b needs ~13 GB
        api_key_env=None,
        rpm=600,
        max_concurrency=1,
        reasoning_effort="none",  # qwen thinking: 1.9 s -> 140 s+ per ticket, often no answer
    ),
}
DEFAULT_CHAIN = ["groq", "cerebras", "openrouter", "ollama"]

LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))  # per provider, SDK backoff
LLM_CACHE_ENABLED = os.getenv("LLM_CACHE", "1") not in ("0", "false", "off")
LLM_CACHE_PATH = CACHE_DIR / "llm_cache.sqlite"


def resolve_chain(
    chain: list[str] | None = None, model_overrides: dict[str, str] | None = None
) -> list[ProviderConfig]:
    """Providers in fallback order. Hosted providers without an API key are skipped.

    Precedence for the model name: workspace override > <NAME>_MODEL env var > default.
    The chain: LLM_CHAIN env var (explicit per-run override, e.g. eval on ollama only) >
    workspace chain > DEFAULT_CHAIN.
    """
    env_chain = os.getenv("LLM_CHAIN")
    if env_chain:
        chain = [c.strip() for c in env_chain.split(",") if c.strip()]
    elif not chain:
        chain = DEFAULT_CHAIN
    overrides = model_overrides or {}
    providers = []
    for name in chain:
        if name not in DEFAULT_PROVIDERS:
            raise ValueError(f"unknown provider {name!r}; known: {sorted(DEFAULT_PROVIDERS)}")
        p = DEFAULT_PROVIDERS[name]
        model = overrides.get(name) or os.getenv(f"{name.upper()}_MODEL") or p.model
        p = replace(p, model=model)
        if name == "ollama":
            p = replace(p, base_url=os.getenv("OLLAMA_BASE_URL") or p.base_url)
        if p.api_key is None:
            continue
        providers.append(p)
    return providers
