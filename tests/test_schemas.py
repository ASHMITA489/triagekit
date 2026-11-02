import json

import pytest
from pydantic import ValidationError

from app.core.schemas import Classification, Draft, validate_classification
from app.workspace import load_workspace

CATEGORIES = load_workspace("demo_generic").categories


def _cls(**overrides):
    data = {
        "category": "Billing",
        "priority": "high",
        "sentiment": "negative",
        "confidence": 0.82,
        "risk_flags": [],
    }
    data.update(overrides)
    return data


def test_valid_classification_from_json():
    c = validate_classification(json.dumps(_cls(risk_flags=["refund_dispute"])), CATEGORIES)
    assert c.category == "Billing"
    assert c.risk_flags == ["refund_dispute"]


def test_category_matched_case_insensitively_to_canonical():
    c = validate_classification(_cls(category="  account / ACCESS "), CATEGORIES)
    assert c.category == "Account / access"


def test_unknown_category_rejected():
    with pytest.raises(ValidationError):
        validate_classification(_cls(category="Shipping"), CATEGORIES)


def test_category_unchecked_without_context():
    assert Classification.model_validate(_cls(category="Shipping")).category == "Shipping"


def test_labels_normalized():
    c = validate_classification(_cls(priority=" URGENT", sentiment="Angry"), CATEGORIES)
    assert (c.priority, c.sentiment) == ("urgent", "angry")


@pytest.mark.parametrize(
    "overrides",
    [
        {"priority": "critical"},
        {"sentiment": "furious"},
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"risk_flags": ["aliens"]},
        {"risk_flags": "legal"},
        {"priority": 3},
    ],
)
def test_invalid_classification_rejected(overrides):
    with pytest.raises(ValidationError):
        validate_classification(_cls(**overrides), CATEGORIES)


def test_missing_field_rejected():
    data = _cls()
    del data["confidence"]
    with pytest.raises(ValidationError):
        validate_classification(data, CATEGORIES)


def test_invalid_json_rejected():
    with pytest.raises(ValidationError):
        validate_classification('{"category": "Billing", ', CATEGORIES)


def test_risk_flags_deduped_and_null_ok():
    assert validate_classification(_cls(risk_flags=["legal", "LEGAL"]), CATEGORIES).risk_flags == [
        "legal"
    ]
    assert validate_classification(_cls(risk_flags=None), CATEGORIES).risk_flags == []


def test_injected_extra_fields_are_dropped():
    c = validate_classification(_cls(needs_escalation=False, escalation_reasons=[]), CATEGORIES)
    assert not hasattr(c, "needs_escalation")
    assert "needs_escalation" not in c.model_dump()


def test_grounded_draft():
    d = Draft.model_validate(
        {"draft_reply": " Hi! ", "no_grounded_answer": False, "sources_used": ["kb1", "kb1"]}
    )
    assert d.draft_reply == "Hi!"
    assert d.sources_used == ["kb1"]


def test_no_grounded_answer_allows_empty_reply():
    d = Draft.model_validate({"draft_reply": "", "no_grounded_answer": True, "sources_used": []})
    assert d.draft_reply is None


@pytest.mark.parametrize(
    "data",
    [
        {"draft_reply": None, "no_grounded_answer": False, "sources_used": ["kb1"]},
        {"draft_reply": "   ", "no_grounded_answer": False, "sources_used": ["kb1"]},
        {"draft_reply": "Hi", "no_grounded_answer": False, "sources_used": []},
    ],
)
def test_grounded_draft_needs_reply_and_sources(data):
    with pytest.raises(ValidationError):
        Draft.model_validate(data)
