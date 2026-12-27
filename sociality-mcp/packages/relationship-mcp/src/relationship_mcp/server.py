"""FastMCP server for relationship abstractions."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from mcp.server.fastmcp import FastMCP

from .schemas import EvidenceSource, ReadingUpdate
from .store import RelationshipStore

mcp = FastMCP("relationship-mcp")


@lru_cache(maxsize=1)
def _store() -> RelationshipStore:
    return RelationshipStore()


@mcp.tool()
def upsert_person(
    person_id: str,
    canonical_name: str,
    aliases: list[str] | None = None,
    role: str | None = None,
) -> dict[str, str]:
    """Create or update a compact person record."""

    return _store().upsert_person(
        person_id=person_id,
        canonical_name=canonical_name,
        aliases=aliases,
        role=role,
    )


@mcp.tool()
def ingest_interaction(
    person_id: str,
    channel: str,
    direction: str,
    text: str,
    ts: str,
) -> dict[str, str]:
    """Append a relationship-relevant interaction and update open-loop heuristics."""

    return _store().ingest_interaction(
        person_id=person_id,
        channel=channel,
        direction=direction,
        text=text,
        ts=ts,
    )


@mcp.tool()
def get_person_model(person_id: str) -> dict[str, Any]:
    """Return a compact relationship abstraction for one person."""

    return _store().get_person_model(person_id=person_id).model_dump(mode="json")


@mcp.tool()
def create_commitment(
    person_id: str,
    text: str,
    due_at: str | None = None,
    source: str = "conversation",
) -> dict[str, str]:
    """Create a reminder or promise that should persist across restarts."""

    return _store().create_commitment(person_id=person_id, text=text, due_at=due_at, source=source)


@mcp.tool()
def complete_commitment(commitment_id: str) -> dict[str, str]:
    """Mark a commitment complete."""

    return _store().complete_commitment(commitment_id)


@mcp.tool()
def list_open_loops(person_id: str, limit: int = 10) -> list[dict[str, Any]]:
    """List currently open loops for a person."""

    return [
        loop.model_dump(mode="json")
        for loop in _store().list_open_loops(person_id=person_id, limit=limit)
    ]


@mcp.tool()
def suggest_followup(person_id: str, context: str) -> dict[str, Any]:
    """Suggest a context-aware follow-up.

    Each suggestion's ``text`` is a ready-made line in the RELATIONSHIP_TONE
    phrasing. ``intent`` and ``topic`` carry the same suggestion without a
    voice, so you can phrase it in your own words instead.
    """

    suggestions = _store().suggest_followup(person_id=person_id, context=context)
    return {"suggestions": [item.model_dump(mode="json") for item in suggestions]}


@mcp.tool()
def record_boundary(
    person_id: str,
    kind: str,
    rule: str,
    source_text: str,
    deny_actions: list[str] | None = None,
) -> dict[str, str]:
    """Record a person-specific communication boundary, in the person's own terms.

    ``deny_actions`` lists what the person ruled out, and ``evaluate_action`` then
    denies it: say, speak_loud, nudge_human, post_tweet, post_text, post_image,
    post_video, share_image, publish, camera_motion, see, listen,
    continuous_listen. Pass only what they actually said; "say" also covers
    "speak_loud". If the rule holds only sometimes ("not while I'm working"),
    leave it empty: the rule is then shown on each evaluation and not enforced.
    "model_mind" stops us modelling what they think or feel.
    """

    return _store().record_boundary(
        person_id=person_id,
        kind=kind,
        rule=rule,
        source_text=source_text,
        deny_actions=deny_actions,
    )


@mcp.tool()
def lift_boundary(boundary_id: str, source_text: str) -> dict[str, str]:
    """Withdraw a recorded boundary, only when the person themselves took it back.

    ``source_text`` is what they said. The id is returned by record_boundary and
    quoted in evaluate_action's reasons.
    """

    return _store().lift_boundary(boundary_id=boundary_id, source_text=source_text)


@mcp.tool()
def observe_person(
    person_id: str,
    observation: str,
    updates: list[ReadingUpdate],
    source: EvidenceSource = "observed",
) -> list[dict[str, Any]]:
    """Update your model of what someone feels, wants, believes, knows, or prefers.

    Call it whenever a message or action tells you something, spoken or not. Read
    between the lines as people do: tone, brevity, what they skip, what they come
    back to, how they took your last reply. You need not be sure, and need not
    ask; put the doubt in ``strength``.

    ``observation`` is what they said or did. ``source`` is "person_said" when
    they spoke to the point themselves, otherwise "observed". Each update names a
    held reading by ``reading_id``, or a new one by ``kind`` (feeling, want,
    belief, knowledge, preference) and ``statement``. ``direction`` is supports or
    contradicts; ``strength`` is weak, moderate, or strong. A polite "I'm fine" is
    weak.

    One observation can move several readings, rival ones included. When a reading
    turns out wrong, contradict it and add the better one in the same call.
    """

    return [
        item.model_dump(mode="json")
        for item in _store().observe_person(
            person_id=person_id, observation=observation, source=source, updates=updates
        )
    ]


@mcp.tool()
def list_person_readings(person_id: str) -> list[dict[str, Any]]:
    """List how you read a person, with confidence and the evidence behind it.

    Show them this when they ask what you think of them.
    """

    return [
        item.model_dump(mode="json")
        for item in _store().list_readings(person_id=person_id)
    ]


@mcp.tool()
def forget_person_reading(reading_id: str) -> dict[str, str]:
    """Delete a reading and its evidence for good, when the person asks for that.

    A reading that was merely wrong is corrected with ``observe_person``. If they
    want no such model at all, record a boundary with
    ``deny_actions=["model_mind"]``.
    """

    return _store().forget_reading(reading_id=reading_id)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
