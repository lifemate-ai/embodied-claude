"""Guesses about the person reach the next reply as guesses."""

import pytest
from test_orchestrator import _compose

from interaction_orchestrator_mcp.plan import plan_response
from interaction_orchestrator_mcp.schemas import PlanResponseInput


@pytest.fixture
def guess(stores):
    return stores["relationship"].record_hypothesis(
        person_id="kouta",
        kind="want",
        statement="助言より、ただ聞いてほしい",
        basis="「今日は会議多くて疲れた」",
        alternative="会議を減らす方法を相談したい",
        wrong_if="どうすればいいか聞いてくる",
    )


def _refute(stores, guess):
    stores["relationship"].check_hypothesis(
        hypothesis_id=guess.id,
        observation="「どう減らしたらいい？」",
        verdict="contradicts",
        source="person_said",
    )


def _plan(ctx, user_text=None):
    # Round-trip through JSON, as the MCP client does.
    return plan_response(
        PlanResponseInput(interaction_context=ctx.model_dump(mode="json"), user_text=user_text)
    )


def test_an_open_guess_is_shown_with_its_rival_and_checked_against_the_reply(stores, guess):
    text = "会議の話の続きなんだけど"
    ctx = _compose(stores, user_text=text)
    for part in (guess.id, guess.statement, guess.alternative, guess.wrong_if):
        assert part in ctx.compact_prompt_block

    plan = _plan(ctx, text)
    assert any("check_person_hypothesis" in item for item in plan.must_include)
    assert any("open guess" in item for item in plan.must_avoid)


def test_an_open_guess_is_no_reason_to_contact_them(stores, guess):
    plan = _plan(_compose(stores))
    assert "contacting them only to test a guess" in plan.must_avoid
    assert not any("check_person_hypothesis" in item for item in plan.must_include)


def test_a_wrong_guess_is_shown_as_wrong(stores, guess):
    _refute(stores, guess)
    ctx = _compose(stores, user_text="続き")
    assert f"[wrong, do not assume again] {guess.statement}" in ctx.compact_prompt_block
    plan = _plan(ctx, "続き")
    assert "acting on a guess that turned out wrong" in plan.must_avoid
    assert not any("open guess" in item for item in plan.must_avoid)


def test_guesses_stay_out_of_public_posts(stores, guess):
    ctx = _compose(stores, channel="x")
    assert ctx.person_hypotheses == []
    assert guess.statement not in ctx.compact_prompt_block


def test_without_guesses_nothing_is_added(stores):
    ctx = _compose(stores, user_text="続き")
    assert "[guesses_about_them]" not in ctx.compact_prompt_block
    assert not any("guess" in item for item in _plan(ctx, "続き").must_avoid)
