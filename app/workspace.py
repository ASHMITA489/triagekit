"""Workspace configuration: the YAML file is the source of truth."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from app.labels import PRIORITIES, RISK_FLAGS, SENTIMENTS
from app.paths import WORKSPACES_DIR


class ToneConfig(BaseModel):
    style: str = "friendly, concise, professional"
    sign_off: str = "Best regards,\nSupport Team"


class EscalationConfig(BaseModel):
    always_escalate_keywords: list[str] = Field(default_factory=list)
    escalate_on_risk_flags: list[str] = Field(default_factory=list)
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    escalate_on_sentiment: list[str] = Field(default_factory=lambda: ["angry"])
    escalate_if_no_grounding: bool = True
    escalate_on_citation_violation: bool = True

    @field_validator("escalate_on_risk_flags")
    @classmethod
    def _known_flags(cls, v: list[str]) -> list[str]:
        unknown = set(v) - set(RISK_FLAGS)
        if unknown:
            raise ValueError(f"unknown risk flags: {sorted(unknown)}")
        return v

    @field_validator("escalate_on_sentiment")
    @classmethod
    def _known_sentiments(cls, v: list[str]) -> list[str]:
        unknown = set(v) - set(SENTIMENTS)
        if unknown:
            raise ValueError(f"unknown sentiments: {sorted(unknown)}")
        return v


class KBSource(BaseModel):
    type: Literal["url", "markdown_dir"]
    value: str


class KBConfig(BaseModel):
    sources: list[KBSource] = Field(default_factory=list)
    chunk_size: int = Field(default=500, gt=50)  # max words per chunk
    top_k: int = Field(default=4, ge=1)


class CorrectionsConfig(BaseModel):
    top_k: int = Field(default=3, ge=0)


class LLMConfig(BaseModel):
    chain: list[str] = Field(default_factory=list)
    model_overrides: dict[str, str] = Field(default_factory=dict)


class WorkspaceConfig(BaseModel):
    name: str
    description: str = ""
    product_name: str = ""
    categories: list[str] = Field(min_length=2)
    skip_draft_categories: list[str] = Field(default_factory=list)
    priority_rubric: dict[str, str]
    tone: ToneConfig = Field(default_factory=ToneConfig)
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)
    kb: KBConfig = Field(default_factory=KBConfig)
    corrections: CorrectionsConfig = Field(default_factory=CorrectionsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    root: Path | None = Field(default=None, exclude=True)

    @field_validator("categories")
    @classmethod
    def _unique_categories(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("categories must be unique")
        return v

    @field_validator("priority_rubric")
    @classmethod
    def _rubric_covers_priorities(cls, v: dict[str, str]) -> dict[str, str]:
        if set(v) != set(PRIORITIES):
            raise ValueError(f"priority_rubric must define exactly {list(PRIORITIES)}")
        return v

    @model_validator(mode="after")
    def _skip_draft_are_categories(self) -> WorkspaceConfig:
        unknown = set(self.skip_draft_categories) - set(self.categories)
        if unknown:
            raise ValueError(f"skip_draft_categories not in categories: {sorted(unknown)}")
        return self

    @property
    def kb_dir_sources(self) -> list[Path]:
        """markdown_dir KB sources, resolved relative to the workspace folder."""
        base = self.root or Path.cwd()
        return [base / s.value for s in self.kb.sources if s.type == "markdown_dir"]


def load_workspace(name_or_path: str | Path) -> WorkspaceConfig:
    """Load by workspace name (folder under workspaces/) or by path to a workspace.yaml."""
    p = Path(name_or_path)
    if p.suffix not in (".yaml", ".yml"):
        p = WORKSPACES_DIR / str(name_or_path) / "workspace.yaml"
    if not p.exists():
        raise FileNotFoundError(f"workspace config not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg = WorkspaceConfig.model_validate(data)
    cfg.root = p.parent
    return cfg
