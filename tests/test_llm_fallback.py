import pytest

from app.config import resolve_chain
from app.llm.cache import ResponseCache
from app.llm.client import AllProvidersFailed, LLMClient
from app.llm.ratelimit import RateLimiter
from tests.fakes import (
    FakeProvider,
    bad_request,
    connection_error,
    factory,
    json_rejected,
    provider,
    rate_limited,
    server_error,
    timeout,
)

MSGS = [{"role": "user", "content": "hi"}]


def _client(fakes, cache=None, **provider_kw):
    providers = [provider(name, **provider_kw) for name in fakes]
    return LLMClient(providers, cache=cache, client_factory=factory(fakes))


def test_first_provider_answers():
    fakes = {"a": FakeProvider(['{"x": 1}']), "b": FakeProvider([])}
    r = _client(fakes).complete(MSGS, prompt_version="t.v1")
    assert (r.text, r.provider, r.model) == ('{"x": 1}', "a", "a-model")
    assert (r.tokens_in, r.tokens_out, r.cached, r.fallback_errors) == (100, 20, False, [])
    assert fakes["b"].calls == []


@pytest.mark.parametrize("error", [rate_limited, server_error, timeout, connection_error])
def test_falls_back_on_provider_errors(error):
    fakes = {"a": FakeProvider([error()]), "b": FakeProvider(["ok"])}
    r = _client(fakes).complete(MSGS, prompt_version="t.v1")
    assert r.provider == "b"
    assert len(r.fallback_errors) == 1 and r.fallback_errors[0].startswith("a: ")
    assert len(fakes["a"].calls) == 1  # API errors are retried by the SDK, not here


def test_json_mode_rejection_retried_without_json_mode():
    fakes = {"a": FakeProvider([json_rejected(), '{"x": 1}']), "b": FakeProvider([])}
    r = _client(fakes).complete(MSGS, prompt_version="t.v1")
    assert (r.provider, r.text, r.fallback_errors) == ("a", '{"x": 1}', [])
    first, second = fakes["a"].calls
    assert "response_format" in first and "response_format" not in second


def test_other_bad_requests_fall_back():
    fakes = {"a": FakeProvider([bad_request()]), "b": FakeProvider(["ok"])}
    r = _client(fakes).complete(MSGS, prompt_version="t.v1")
    assert r.provider == "b" and r.fallback_errors == ["a: BadRequestError 400"]
    assert len(fakes["a"].calls) == 1


def test_empty_response_retried_once_on_same_provider():
    fakes = {"a": FakeProvider(["   ", "ok"]), "b": FakeProvider([])}
    r = _client(fakes).complete(MSGS, prompt_version="t.v1")
    assert (r.provider, r.text, r.fallback_errors) == ("a", "ok", [])
    assert len(fakes["a"].calls) == 2


def test_falls_back_after_repeated_empty_responses():
    fakes = {"a": FakeProvider(["   ", None]), "b": FakeProvider(["ok"])}
    r = _client(fakes).complete(MSGS, prompt_version="t.v1")
    assert r.provider == "b"
    assert r.fallback_errors == ["a: empty response"]


def test_all_fail():
    fakes = {"a": FakeProvider([rate_limited()]), "b": FakeProvider([server_error()])}
    with pytest.raises(AllProvidersFailed) as exc:
        _client(fakes).complete(MSGS, prompt_version="t.v1")
    assert exc.value.errors == ["a: RateLimitError 429", "b: InternalServerError 500"]


def test_non_api_errors_are_not_swallowed():
    fakes = {"a": FakeProvider([KeyError("bug")]), "b": FakeProvider(["ok"])}
    with pytest.raises(KeyError):
        _client(fakes).complete(MSGS, prompt_version="t.v1")


def test_request_shape():
    fakes = {"a": FakeProvider(["ok", "ok"])}
    client = _client(fakes, reasoning_effort="low")
    client.complete(MSGS, prompt_version="t.v1")
    client.complete(MSGS, prompt_version="t.v1", json_mode=False)
    first, second = fakes["a"].calls
    assert first["model"] == "a-model" and first["temperature"] == 0.0
    assert first["response_format"] == {"type": "json_object"}
    assert first["reasoning_effort"] == "low"
    assert "response_format" not in second


def test_no_reasoning_effort_unless_configured():
    fakes = {"a": FakeProvider(["ok"])}
    _client(fakes).complete(MSGS, prompt_version="t.v1")
    assert "reasoning_effort" not in fakes["a"].calls[0]


def test_cache_hit_skips_providers():
    cache = ResponseCache(":memory:")
    fakes = {"a": FakeProvider(["ok"])}
    client = _client(fakes, cache=cache)
    client.complete(MSGS, prompt_version="t.v1")
    r = client.complete(MSGS, prompt_version="t.v1")
    assert r.cached and r.text == "ok" and r.provider == "a" and r.tokens_in == 100
    assert len(fakes["a"].calls) == 1


def test_cache_keyed_on_prompt_version_and_content():
    cache = ResponseCache(":memory:")
    fakes = {"a": FakeProvider(["v1", "v2", "other"])}
    client = _client(fakes, cache=cache)
    assert client.complete(MSGS, prompt_version="t.v1").text == "v1"
    assert client.complete(MSGS, prompt_version="t.v2").text == "v2"
    assert client.complete([{"role": "user", "content": "yo"}], prompt_version="t.v1").text == (
        "other"
    )


def test_cache_finds_answer_from_fallback_provider():
    cache = ResponseCache(":memory:")
    fakes = {"a": FakeProvider([rate_limited()]), "b": FakeProvider(["from b"])}
    client = _client(fakes, cache=cache)
    client.complete(MSGS, prompt_version="t.v1")
    r = client.complete(MSGS, prompt_version="t.v1")
    assert r.cached and r.provider == "b"
    assert len(fakes["a"].calls) == 1  # not retried on the cached call


def test_cache_persists_on_disk(tmp_path):
    path = tmp_path / "c.sqlite"
    fakes = {"a": FakeProvider(["ok"])}
    _client(fakes, cache=ResponseCache(path)).complete(MSGS, prompt_version="t.v1")
    r = _client({"a": FakeProvider([])}, cache=ResponseCache(path)).complete(
        MSGS, prompt_version="t.v1"
    )
    assert r.cached and r.text == "ok"


def test_no_providers_rejected():
    with pytest.raises(ValueError):
        LLMClient([])


def test_rate_limiter_spaces_request_starts():
    sleeps: list[float] = []
    limiter = RateLimiter(rpm=60, clock=lambda: 100.0, sleep=sleeps.append)
    for _ in range(3):
        with limiter.slot():
            pass
    assert sleeps == [1.0, 2.0]  # first starts immediately


def test_rate_limiter_no_wait_when_spaced_out():
    now = [0.0]
    sleeps: list[float] = []
    limiter = RateLimiter(rpm=60, clock=lambda: now[0], sleep=sleeps.append)
    for _ in range(3):
        with limiter.slot():
            pass
        now[0] += 5.0
    assert sleeps == []


def test_resolve_chain_skips_hosted_providers_without_keys(monkeypatch):
    for var in ("GROQ_API_KEY", "CEREBRAS_API_KEY", "OPENROUTER_API_KEY", "LLM_CHAIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert [p.name for p in resolve_chain()] == ["groq", "ollama"]


def test_resolve_chain_model_precedence(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GROQ_MODEL", "from-env")
    assert resolve_chain(["groq"])[0].model == "from-env"
    assert resolve_chain(["groq"], {"groq": "from-workspace"})[0].model == "from-workspace"


def test_resolve_chain_env_overrides_workspace_chain(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("LLM_CHAIN", "ollama")
    assert [p.name for p in resolve_chain()] == ["ollama"]
    assert [p.name for p in resolve_chain(["groq", "ollama"])] == ["ollama"]
    monkeypatch.delenv("LLM_CHAIN")
    assert [p.name for p in resolve_chain(["groq", "ollama"])] == ["groq", "ollama"]


def test_resolve_chain_unknown_provider(monkeypatch):
    monkeypatch.delenv("LLM_CHAIN", raising=False)
    with pytest.raises(ValueError):
        resolve_chain(["nope"])
