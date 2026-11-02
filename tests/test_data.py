import pandas as pd

from app.paths import EVAL_DIR
from app.workspace import load_workspace
from eval.data import available_targets, load_labeled, validate

SYNTHETIC = EVAL_DIR / "datasets" / "synthetic_labeled" / "demo_generic.csv"


def test_synthetic_dataset_is_valid():
    df = load_labeled(SYNTHETIC)
    assert validate(df, load_workspace("demo_generic")) == []
    assert available_targets(df) == ["category", "priority", "sentiment"]


def test_every_category_in_both_splits():
    df = load_labeled(SYNTHETIC)
    counts = df.groupby(["category", "split"]).size().unstack(fill_value=0)
    assert (counts["train"] > 0).all() and (counts["test"] > 0).all()


def test_escalation_cases_present():
    df = load_labeled(SYNTHETIC)
    assert df["must_escalate"].sum() >= 10
    assert df["tags"].str.contains("injection").sum() >= 2


def test_validate_catches_problems(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame(
        {
            "id": ["1", "1"],
            "text": ["hello", ""],
            "category": ["Billing", "Nope"],
            "priority": ["low", "critical"],
            "split": ["train", "dev"],
        }
    ).to_csv(p, index=False)
    errors = validate(load_labeled(p), load_workspace("demo_generic"))
    joined = " ".join(errors)
    for needle in ["duplicate ids", "unknown split", "empty ticket", "Nope", "critical", "test"]:
        assert needle in joined
