"""How we read the person shapes the next reply, at the confidence we have."""

import pytest
from relationship_mcp.schemas import ReadingUpdate
from test_orchestrator import _compose

from interaction_orchestrator_mcp.plan import plan_response
from interaction_orchestrator_mcp.schemas import PlanResponseInput


@pytest.fixture
def reading(stores):
    [item] = stores["relationship"].observe_person(
        person_id="kouta",
        observation="返事が短く、話を切り上げた",
        source="observed",
        updates=[ReadingUpdate(kind="want", statement="今は一人になりたい", strength="strong")],
    )
    return item


def _plan(ctx, user_text=None):
    # Round-trip through JSON, as the MCP client does.
    return plan_response(
        PlanResponseInput(interaction_context=ctx.model_dump(mode="json"), user_text=user_text)
    )


def test_an_inferred_reading_shapes_the_reply_without_confirmation(stores, reading):
    ctx = _compose(stores, user_text="うん")
    assert f"[likely 0.83 want {reading.id}] {reading.statement}" in ctx.compact_prompt_block
    plan = _plan(ctx, "うん")
    assert any("without waiting for them to spell it out" in item for item in plan.must_include)
    assert any("telling them what they feel" in item for item in plan.must_avoid)


def test_every_message_updates_the_model_even_when_it_is_empty(stores):
    plan = _plan(_compose(stores, user_text="うん"), "うん")
    assert any("observe_person" in item for item in plan.must_include)
    assert not any("observe_person" in item for item in _plan(_compose(stores)).must_include)


def test_a_reading_turned_around_is_shown_as_unlikely(stores, reading):
    stores["relationship"].observe_person(
        person_id="kouta",
        observation="「もうちょい話そうや」",
        source="person_said",
        updates=[ReadingUpdate(reading_id=reading.id, direction="contradicts")],
    )
    ctx = _compose(stores, user_text="続き")
    assert f"[probably not 0.14 want {reading.id}]" in ctx.compact_prompt_block


def test_readings_stay_out_of_public_posts(stores, reading):
    ctx = _compose(stores, channel="x")
    assert ctx.person_readings == []
    assert reading.statement not in ctx.compact_prompt_block
