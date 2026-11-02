import pytest

from eval.metrics import classification_metrics


def test_perfect_predictions():
    m = classification_metrics(["a", "b", "b"], ["a", "b", "b"], ["a", "b"])
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["confusion"]["matrix"] == [[1, 0], [0, 2]]


def test_known_values():
    m = classification_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert m["accuracy"] == 0.75
    # a: p=1, r=.5, f1=.667 ; b: p=.667, r=1, f1=.8
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_zero_support_label_excluded_from_macro_f1():
    m = classification_metrics(["a", "a"], ["a", "a"], ["a", "b", "c"])
    assert m["macro_f1"] == 1.0
    assert m["confusion"]["labels"] == ["a", "b", "c"]


def test_unexpected_predicted_label_kept_in_confusion():
    m = classification_metrics(["a"], ["zzz"], ["a"])
    assert m["confusion"]["labels"] == ["a", "zzz"]
    assert m["accuracy"] == 0.0
