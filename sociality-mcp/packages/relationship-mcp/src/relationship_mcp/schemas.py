"""Schemas for relationship-mcp."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CommitmentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    due_at: str | None = None
    source: str


class OpenLoopRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    topic: str
    status: str


class RitualRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    cadence: str


class SuggestionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    reason: str
    # The tone-independent parts of the suggestion (#173): what the line is
    # for, and the disclosure it refers to, if any.
    intent: str = "continue_open_thread"
    topic: str | None = None


class PreferenceRecord(BaseModel):
    """A preference with evidence, confidence, and provenance."""

    model_config = ConfigDict(extra="forbid")

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    source: Literal["explicit", "inferred", "seeded"] = "inferred"


HypothesisKind = Literal["feeling", "want", "belief", "knowledge", "preference"]
HypothesisStatus = Literal["open", "confirmed", "refuted"]
CheckVerdict = Literal["supports", "contradicts", "unclear"]
CheckSource = Literal["person_said", "observed"]


class HypothesisCheck(BaseModel):
    """What the person said or did afterwards, and how it bore on the guess."""

    model_config = ConfigDict(extra="forbid")

    observation: str
    verdict: CheckVerdict
    source: CheckSource
    ts: str


class PersonHypothesis(BaseModel):
    """A guess about another mind, kept together with what would disprove it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    person_id: str
    kind: HypothesisKind
    statement: str
    basis: str
    alternative: str
    wrong_if: str
    status: HypothesisStatus
    # False once too old to say anything about the person now.
    current: bool
    revises_id: str | None = None
    created_at: str
    updated_at: str
    checks: list[HypothesisCheck] = Field(default_factory=list)


class PersonModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    person_id: str
    canonical_name: str
    aliases: list[str]
    role: str | None = None
    salient_preferences: list[PreferenceRecord]
    open_loops: list[OpenLoopRecord]
    active_commitments: list[CommitmentRecord]
    rituals: list[RitualRecord]
    boundaries: list[str]
    relationship_summary: str
    last_updated: str
