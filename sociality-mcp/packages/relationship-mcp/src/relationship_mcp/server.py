"""FastMCP server for relationship abstractions."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from mcp.server.fastmcp import FastMCP

from .schemas import CheckSource, CheckVerdict, HypothesisKind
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
    "hypothesize" stops guesses about what they think or feel.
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
def record_person_hypothesis(
    person_id: str,
    kind: HypothesisKind,
    statement: str,
    basis: str,
    alternative: str,
    wrong_if: str,
    revises_id: str | None = None,
) -> dict[str, Any]:
    """Keep a guess about what someone feels, wants, believes, knows, or prefers.

    Only for a guess that would change how you treat them. If they told you
    outright, there is nothing to guess; if asking is easy, ask.

    ``basis`` is what they said or did, not your reading of it. ``alternative``
    is another reading that fits the same basis. ``wrong_if`` is what they might
    say or do that would show the guess is wrong. When a guess turned out wrong
    and you have a better one, pass the old id as ``revises_id``.
    """

    return _store().record_hypothesis(
        person_id=person_id,
        kind=kind,
        statement=statement,
        basis=basis,
        alternative=alternative,
        wrong_if=wrong_if,
        revises_id=revises_id,
    ).model_dump(mode="json")


@mcp.tool()
def check_person_hypothesis(
    hypothesis_id: str,
    observation: str,
    verdict: CheckVerdict,
    source: CheckSource,
) -> dict[str, Any]:
    """Hold a guess against what the person said or did after it was made.

    Look for the ``wrong_if`` first. ``source="person_said"`` means they spoke to
    this point themselves, and ``observation`` quotes them; only that can confirm
    a guess. ``observed`` is behaviour you interpreted, which can count against a
    guess but never settles it. Silence, politeness, or a change of subject is
    ``unclear``, and so is not having denied it.
    """

    return _store().check_hypothesis(
        hypothesis_id=hypothesis_id,
        observation=observation,
        verdict=verdict,
        source=source,
    ).model_dump(mode="json")


@mcp.tool()
def list_person_hypotheses(person_id: str) -> list[dict[str, Any]]:
    """List every guess held about a person, with its basis and checks.

    Show them this when they ask what you assume about them.
    """

    return [
        item.model_dump(mode="json")
        for item in _store().list_hypotheses(person_id=person_id)
    ]


@mcp.tool()
def forget_person_hypothesis(hypothesis_id: str) -> dict[str, str]:
    """Delete a guess and its checks for good, when the person asks for that.

    A guess that was merely wrong should be checked as ``contradicts`` instead,
    so it is not made again. If they want no guesses at all, record a boundary
    with ``deny_actions=["hypothesize"]``.
    """

    return _store().forget_hypothesis(hypothesis_id=hypothesis_id)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
