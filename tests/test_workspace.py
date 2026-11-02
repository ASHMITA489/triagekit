import pytest
from pydantic import ValidationError

from app.paths import WORKSPACES_DIR
from app.workspace import WorkspaceConfig, load_workspace


@pytest.mark.parametrize("name", ["demo_generic", "_template"])
def test_workspaces_load(name):
    ws = load_workspace(name)
    assert len(ws.categories) == 8
    assert ws.root == WORKSPACES_DIR / name


def test_load_by_path():
    ws = load_workspace(WORKSPACES_DIR / "demo_generic" / "workspace.yaml")
    assert ws.name == "demo_generic"


def test_rejects_duplicate_categories():
    with pytest.raises(ValidationError):
        WorkspaceConfig(
            name="x",
            categories=["A", "A"],
            priority_rubric={p: "" for p in ["low", "medium", "high", "urgent"]},
        )


def test_rejects_incomplete_priority_rubric():
    with pytest.raises(ValidationError):
        WorkspaceConfig(name="x", categories=["A", "B"], priority_rubric={"low": ""})


def test_rejects_unknown_risk_flag():
    with pytest.raises(ValidationError):
        WorkspaceConfig(
            name="x",
            categories=["A", "B"],
            priority_rubric={p: "" for p in ["low", "medium", "high", "urgent"]},
            escalation={"escalate_on_risk_flags": ["aliens"]},
        )
