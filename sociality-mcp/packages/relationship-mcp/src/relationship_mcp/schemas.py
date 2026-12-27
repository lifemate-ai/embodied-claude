"""Schemas for relationship-mcp."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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


ReadingKind = Literal["feeling", "want", "belief", "knowledge", "preference"]
EvidenceSource = Literal["observed", "person_said"]
EvidenceDirection = Literal["supports", "contradicts"]
EvidenceStrength = Literal["weak", "moderate", "strong"]


class ReadingUpdate(BaseModel):
    """What one observation says about one reading, new or already held."""

    model_config = ConfigDict(extra="forbid")

    reading_id: str | None = None
    kind: ReadingKind | None = None
    statement: str | None = None
    direction: EvidenceDirection = "supports"
    strength: EvidenceStrength = "moderate"

    @model_validator(mode="after")
    def _names_a_reading(self) -> ReadingUpdate:
        if self.reading_id is None and not (self.kind and (self.statement or "").strip()):
            raise ValueError("give a reading_id, or a kind and statement for a new reading")
        return self


class ReadingEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observation: str
    source: EvidenceSource
    direction: EvidenceDirection
    strength: EvidenceStrength
    confidence_before: float
    ts: str


class PersonReading(BaseModel):
    """Something we take to be true of a person's mind, and how sure we are now."""

    model_config = ConfigDict(extra="forbid")

    id: str
    person_id: str
    kind: ReadingKind
    statement: str
    confidence: float = Field(ge=0.0, le=1.0)
    # True once time has worn it down to "don't know".
    faded: bool
    created_at: str
    updated_at: str
    evidence: list[ReadingEvidence] = Field(default_factory=list)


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
