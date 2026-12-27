"""A guess about a person must stay correctable by that person."""

import pytest
from freezegun import freeze_time

GUESS = {
    "person_id": "kouta",
    "kind": "want",
    "statement": "助言より、ただ聞いてほしい",
    "basis": "「今日は会議多くて疲れた」",
    "alternative": "会議を減らす方法を相談したい",
    "wrong_if": "どうすればいいか聞いてくる",
}


def _check(store, hypothesis_id, verdict, source, observation="「どうしたらいいと思う？」"):
    return store.check_hypothesis(
        hypothesis_id=hypothesis_id, observation=observation, verdict=verdict, source=source
    )


@pytest.mark.parametrize("field", ["basis", "alternative", "wrong_if"])
def test_a_guess_needs_grounds_a_rival_and_a_way_to_fail(store, field):
    with pytest.raises(ValueError, match=field):
        store.record_hypothesis(**{**GUESS, field: " "})


def test_the_statement_is_not_its_own_alternative(store):
    with pytest.raises(ValueError, match="alternative"):
        store.record_hypothesis(**{**GUESS, "alternative": GUESS["statement"] + "。"})


def test_only_the_person_confirms_a_guess(store):
    guess = store.record_hypothesis(**GUESS)
    assert _check(store, guess.id, "supports", "observed").status == "open"
    assert _check(store, guess.id, "unclear", "person_said").status == "open"
    assert _check(store, guess.id, "supports", "person_said").status == "confirmed"


def test_interpreted_behaviour_does_not_override_their_words(store):
    guess = store.record_hypothesis(**GUESS)
    _check(store, guess.id, "supports", "person_said")
    assert _check(store, guess.id, "contradicts", "observed").status == "confirmed"
    assert _check(store, guess.id, "contradicts", "person_said").status == "refuted"
    assert _check(store, guess.id, "supports", "observed").status == "refuted"


def test_the_basis_cannot_be_reused_as_the_check(store):
    guess = store.record_hypothesis(**GUESS)
    with pytest.raises(ValueError, match="basis"):
        _check(store, guess.id, "supports", "person_said", observation=GUESS["basis"])


def test_a_guess_they_denied_is_not_made_again_until_they_say_otherwise(store):
    guess = store.record_hypothesis(**GUESS)
    _check(store, guess.id, "contradicts", "person_said")
    with pytest.raises(ValueError, match=guess.id):
        store.record_hypothesis(**GUESS)

    _check(store, guess.id, "supports", "person_said", observation="「やっぱり聞いてほしい」")
    assert store.record_hypothesis(**GUESS).status == "confirmed"


def test_a_revision_points_at_the_guess_it_replaces(store):
    first = store.record_hypothesis(**GUESS)
    _check(store, first.id, "contradicts", "person_said")
    revised = store.record_hypothesis(
        **{**GUESS, "statement": GUESS["alternative"], "alternative": "雑談の続き"},
        revises_id=first.id,
    )
    assert revised.revises_id == first.id
    with pytest.raises(ValueError, match="someone else"):
        store.record_hypothesis(**{**GUESS, "person_id": "aki"}, revises_id=first.id)


def test_a_feeling_goes_out_of_date_and_observation_does_not_prolong_it(store):
    feeling = {**GUESS, "kind": "feeling", "statement": "疲れている"}
    with freeze_time("2026-04-15T10:00:00Z"):
        guess = store.record_hypothesis(**feeling)
    with freeze_time("2026-04-15T20:00:00Z"):
        _check(store, guess.id, "supports", "observed")
        assert len(store.current_hypotheses(person_id="kouta")) == 1
    with freeze_time("2026-04-16T10:00:00Z"):
        assert store.current_hypotheses(person_id="kouta") == []
        assert [item.id for item in store.list_hypotheses(person_id="kouta")] == [guess.id]
        assert store.record_hypothesis(**feeling).id != guess.id


def test_the_person_can_have_a_guess_deleted(store):
    guess = store.record_hypothesis(**GUESS)
    _check(store, guess.id, "supports", "observed")
    store.forget_hypothesis(hypothesis_id=guess.id)
    assert store.list_hypotheses(person_id="kouta") == []
    assert store.db.fetchall("SELECT * FROM person_hypothesis_checks") == []


def test_the_person_can_decline_guesses_altogether(store):
    store.record_hypothesis(**GUESS)
    boundary = store.record_boundary(
        person_id="kouta",
        kind="privacy",
        rule="気持ちを推測しない",
        source_text="勝手に気持ちを決めつけんといて",
        deny_actions=["hypothesize"],
    )
    assert "evaluate_action" not in boundary["enforcement"]
    assert store.current_hypotheses(person_id="kouta") == []
    with pytest.raises(ValueError, match="asked not to be guessed about"):
        store.record_hypothesis(**{**GUESS, "statement": "別の推測"})

    store.lift_boundary(boundary_id=boundary["boundary_id"], source_text="推測してもええよ")
    assert len(store.current_hypotheses(person_id="kouta")) == 1


def test_only_a_confirmed_preference_enters_the_person_model(store):
    guess = store.record_hypothesis(
        **{**GUESS, "kind": "preference", "statement": "短い返事が好き"}
    )
    _check(store, guess.id, "supports", "observed")
    assert store.get_person_model(person_id="kouta").salient_preferences == []

    _check(store, guess.id, "supports", "person_said", observation="「短いほうが助かる」")
    [preference] = store.get_person_model(person_id="kouta").salient_preferences
    assert preference.text == "短い返事が好き"
    assert preference.source == "explicit"
    assert preference.evidence == ["「短いほうが助かる」"]
