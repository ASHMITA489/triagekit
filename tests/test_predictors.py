import pytest

from eval.predictors import get_predictor


def test_tfidf_learns_toy_task():
    texts = ["refund my invoice", "invoice charge twice", "cannot log in", "password reset login"]
    labels = ["Billing", "Billing", "Account", "Account"]
    p = get_predictor("tfidf")
    p.fit(texts, labels)
    preds = p.predict(["second charge on invoice", "login password broken"])
    assert preds == ["Billing", "Account"]


def test_unknown_predictor():
    with pytest.raises(ValueError):
        get_predictor("nope")


@pytest.mark.slow
def test_embedding_baseline_learns_toy_task():
    texts = ["refund my invoice", "invoice charge twice", "cannot log in", "password reset login"]
    labels = ["Billing", "Billing", "Account", "Account"]
    p = get_predictor("embed")
    p.fit(texts, labels)
    assert p.predict(["I was billed two times"]) == ["Billing"]
