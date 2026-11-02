"""Load and validate labeled ticket datasets.

Two CSV shapes are accepted:
- workspace synthetic sets: id, subject, body, category, priority, sentiment,
  must_escalate, tags, split, verified
- public sets: id, text, category, split (optionally intent)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.labels import PRIORITIES, SENTIMENTS
from app.workspace import WorkspaceConfig

SPLITS = {"train", "test"}
TARGETS = ("category", "priority", "sentiment")


def load_labeled(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"id", "category", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if "text" not in df.columns:
        if not {"subject", "body"} <= set(df.columns):
            raise ValueError(f"{path}: need either 'text' or 'subject'+'body'")
        df["text"] = (df["subject"].str.strip() + "\n\n" + df["body"].str.strip()).str.strip()
    if "must_escalate" in df.columns:
        df["must_escalate"] = df["must_escalate"].str.strip().isin(["1", "true", "True", "yes"])
    return df


def available_targets(df: pd.DataFrame) -> list[str]:
    return [t for t in TARGETS if t in df.columns and (df[t] != "").all()]


def validate(df: pd.DataFrame, workspace: WorkspaceConfig | None = None) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    errors: list[str] = []
    dup = df["id"][df["id"].duplicated()].tolist()
    if dup:
        errors.append(f"duplicate ids: {dup}")
    bad_split = sorted(set(df["split"]) - SPLITS)
    if bad_split:
        errors.append(f"unknown split values: {bad_split}")
    if (df["text"].str.len() == 0).any():
        errors.append("empty ticket text in ids: " + ", ".join(df["id"][df["text"] == ""]))
    if workspace is not None:
        bad = sorted(set(df["category"]) - set(workspace.categories))
        if bad:
            errors.append(f"categories not in workspace '{workspace.name}': {bad}")
    if "priority" in df.columns:
        bad = sorted(set(df["priority"]) - set(PRIORITIES))
        if bad:
            errors.append(f"unknown priorities: {bad}")
    if "sentiment" in df.columns:
        bad = sorted(set(df["sentiment"]) - set(SENTIMENTS))
        if bad:
            errors.append(f"unknown sentiments: {bad}")
    for split in SPLITS:
        if not (df["split"] == split).any():
            errors.append(f"no rows in split '{split}'")
    return errors


def label_order(target: str, df: pd.DataFrame, workspace: WorkspaceConfig | None) -> list[str]:
    """Stable label order for reports and confusion matrices."""
    if target == "category" and workspace is not None:
        return list(workspace.categories)
    if target == "priority":
        return list(PRIORITIES)
    if target == "sentiment":
        return list(SENTIMENTS)
    return sorted(df[target].unique())
