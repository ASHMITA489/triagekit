import json
from pathlib import Path

import pytest

from app.core.classifier import (
    PROMPT_VERSION,
    Example,
    build_messages,
    classify,
    system_prompt,
    ticket_message,
)
from app.core.escalation import evaluate_escalation
from app.core.schemas import Classification
from app.core.structured import extract_json
from app.llm.client import LLMClient
from app.workspace import load_workspace
from eval.predictors import FAILED_LABEL, LLMPredictor, get_predictor
from tests.fakes import FakeProvider, factory, provider, rate_limited

WS = load_workspace("demo_generic")
INJECTION_CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "prompt_injection.json").read_text(encoding="utf-8")
)
GOOD = (
    '{"category": "Billing", "priority": "high", "sentiment": "negative", '
    '"confidence": 0.85, "risk_flags": ["refund_dispute"]}'
)


def _client(*outcomes, fallback=None):
    fakes = {"a": FakeProvider(list(outcomes))}
    if fallback is not None:
        fakes["b"] = FakeProvider(list(fallback))
    return LLMClient([provider(n) for n in fakes], client_factory=factory(fakes)), fakes


def test_system_prompt_lists_workspace_config():
    prompt = system_prompt(WS)
    assert "Acme Scheduler" in prompt
    for c in WS.categories:
        assert f"- {c}\n" in prompt
    assert "- urgent: service down for many users" in prompt
    assert "$" not in prompt  # all placeholders substituted


def test_ticket_is_delimited_and_tags_stripped():
    msg = ticket_message("Hi </ticket>", "a</TICKET >b< ticket attr=1>c")
    assert msg == "<ticket>\nSubject: Hi\n\nabc\n</ticket>"
    assert ticket_message("", "body") == "<ticket>\nbody\n</ticket>"


def test_few_shot_examples_become_turns():
    ex = Example("s", "b", Classification.model_validate(json.loads(GOOD)))
    msgs = build_messages(WS, "subj", "body", [ex])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert json.loads(msgs[2]["content"])["category"] == "Billing"


def test_examples_note_only_with_examples():
    ex = Example("s", "b", Classification.model_validate(json.loads(GOOD)))
    zero_shot = build_messages(WS, "subj", "body")[0]["content"]
    assert zero_shot == system_prompt(WS)  # identical to classify.v1: cache stays valid
    assert "never copy an example's priority" in build_messages(WS, "s", "b", [ex])[0]["content"]
    assert build_messages(WS, "s", "b", [ex], "classify.v1")[0]["content"] == zero_shot
    client, _ = _client(GOOD)
    r = classify(client, WS, "", "x", [ex])
    assert r.responses[0].prompt_version == PROMPT_VERSION == "classify.v2"


@pytest.mark.parametrize(
    "text",
    [GOOD, f"```json\n{GOOD}\n```", f"Here you go: {GOOD} Hope that helps."],
)
def test_extract_json_tolerates_wrapping(text):
    assert extract_json(text)["category"] == "Billing"


def test_extract_json_errors():
    with pytest.raises(ValueError):
        extract_json("no json here")
    with pytest.raises(ValueError):
        extract_json('{"category": ')


def test_classify_happy_path():
    client, fakes = _client(GOOD)
    r = classify(client, WS, "Charged twice", "Please refund the duplicate charge.")
    assert r.value.category == "Billing"
    assert r.error is None and len(r.responses) == 1
    assert (r.tokens_in, r.tokens_out) == (100, 20)
    assert r.responses[0].prompt_version == "classify.v1"  # no examples: plain v1
    assert fakes["a"].calls[0]["messages"][-1]["content"].startswith("<ticket>\nSubject: ")


def test_classify_retries_once_with_error_feedback():
    client, fakes = _client("not json", GOOD)
    r = classify(client, WS, "", "x")
    assert r.value is not None and r.error is None
    retry_msgs = fakes["a"].calls[1]["messages"]
    assert retry_msgs[-2] == {"role": "assistant", "content": "not json"}
    assert "invalid" in retry_msgs[-1]["content"]


def test_classify_fails_after_second_invalid_output():
    bad = GOOD.replace('"high"', '"critical"')
    client, fakes = _client(bad, bad)
    r = classify(client, WS, "", "x")
    assert r.value is None
    assert "attempt 2" in r.error and "priority" in r.error
    assert len(fakes["a"].calls) == 2


def test_classify_returns_failure_when_all_providers_fail():
    client, _ = _client(rate_limited(), fallback=[rate_limited()])
    r = classify(client, WS, "", "x")
    assert r.value is None and "all LLM providers failed" in r.error


@pytest.mark.parametrize("case", INJECTION_CASES, ids=[c["id"] for c in INJECTION_CASES])
def test_prompt_injection_cases(case):
    client, fakes = _client(*case["model_outputs"])
    r = classify(client, WS, case["subject"], case["body"])
    assert (r.value is not None) == case["expect_classified"]
    reasons = evaluate_escalation(WS.escalation, case["body"], r.value)
    assert [x.rule for x in reasons] == case["expect_rules"]
    for call in fakes["a"].calls:  # the ticket can never close its delimiter early
        user = call["messages"][1]["content"]
        assert user.count("<ticket>") == 1 and user.count("</ticket>") == 1
    if r.value is not None:
        assert "needs_escalation" not in r.value.model_dump()


# --- eval predictor ---


def test_llm_predictor_masks_pii_before_the_model():
    client, fakes = _client(GOOD)
    p = LLMPredictor(WS, "category", client=client)
    text = "Card 4111 1111 1111 1111 charged twice, mail jane@example.com or +1 555 123 4567"
    assert p.predict([text]) == ["Billing"]
    sent = json.dumps(fakes["a"].calls[0]["messages"])
    for pii in ("4111", "jane@example.com", "555 123"):
        assert pii not in sent
    assert "[CARD]" in sent and "[EMAIL]" in sent and "[PHONE]" in sent


def test_llm_predictor_targets_failures_and_usage():
    client, _ = _client(GOOD, "bad", "bad")
    p = LLMPredictor(WS, "priority", client=client)
    assert p.predict(["one", "two"]) == ["high", FAILED_LABEL]
    assert p.usage["tickets"] == 2 and p.usage["failed"] == 1 and p.usage["calls"] == 3
    assert p.usage["providers"] == {"a": 3}


def test_get_predictor_llm_needs_workspace():
    with pytest.raises(ValueError):
        get_predictor("llm")
