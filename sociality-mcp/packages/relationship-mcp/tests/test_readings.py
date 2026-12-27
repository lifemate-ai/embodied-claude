"""The model of a person follows what they show, not only what they spell out."""

import pytest
from freezegun import freeze_time
from pydantic import ValidationError

from relationship_mcp.schemas import ReadingUpdate

NOW = "2026-04-15T10:00:00Z"


@pytest.fixture(autouse=True)
def _frozen():
    with freeze_time(NOW):
        yield


def _observe(store, observation, *, source="observed", person_id="kouta", **update):
    if "reading_id" not in update:
        update = {"kind": "feeling", "statement": "疲れている", **update}
    [reading] = store.observe_person(
        person_id=person_id,
        observation=observation,
        source=source,
        updates=[ReadingUpdate(**update)],
    )
    return reading


def test_unspoken_cues_alone_make_a_reading_likely(store):
    first = _observe(store, "返事がいつもより短い", strength="weak")
    second = _observe(store, "ため息をついた")
    third = _observe(store, "「まあ、ええわ」と話を切った")
    assert 0.5 < first.confidence < second.confidence < third.confidence
    assert third.confidence > 0.8
    assert first.id == third.id


def test_cues_the_other_way_bring_it_back_down(store):
    _observe(store, "返事がいつもより短い")
    reading = _observe(store, "冗談を言って笑っている", direction="contradicts", strength="strong")
    assert reading.confidence < 0.5


def test_a_plain_denial_outweighs_everything_we_inferred(store):
    for cue in ("短い返事", "ため息", "既読のまま", "声が低い"):
        _observe(store, cue)
    reading = _observe(
        store, "「いや全然疲れてへんって」", source="person_said", direction="contradicts"
    )
    assert reading.confidence < 0.2


def test_a_polite_denial_only_softens_the_reading(store):
    for cue in ("短い返事", "ため息", "声が低い"):
        _observe(store, cue)
    reading = _observe(
        store, "「大丈夫やで」", source="person_said", direction="contradicts", strength="weak"
    )
    assert 0.6 < reading.confidence < 0.94


def test_going_over_the_same_words_again_adds_nothing(store):
    first = _observe(store, "ため息をついた")
    again = _observe(store, "ため息をついた。")
    assert again.confidence == first.confidence
    assert len(again.evidence) == 1


def test_one_observation_moves_rival_readings_together(store):
    wrong = _observe(store, "「会議多すぎ」", kind="want", statement="ただ聞いてほしい")
    better, corrected = store.observe_person(
        person_id="kouta",
        observation="「どう減らしたらいい？」",
        source="person_said",
        updates=[
            ReadingUpdate(kind="want", statement="会議を減らす相談をしたい"),
            ReadingUpdate(reading_id=wrong.id, direction="contradicts"),
        ],
    )
    assert better.confidence > 0.8
    assert corrected.confidence < 0.2


def test_feelings_fade_sooner_than_preferences(store):
    _observe(store, "ため息をついた", strength="strong")
    _observe(store, "短文に返事が早い", kind="preference", statement="短い返事が好き")
    with freeze_time("2026-04-17T10:00:00Z"):
        assert [item.statement for item in store.current_readings(person_id="kouta")] == [
            "短い返事が好き"
        ]
        assert len(store.list_readings(person_id="kouta")) == 2


def test_misreading_someone_makes_the_next_cue_of_that_kind_count_for_less(store):
    before = _observe(store, "腕を組んだ", statement="退屈している")
    for statement in ("怒っている", "焦っている", "落ち込んでいる"):
        _observe(store, f"{statement}ように見えた", statement=statement)
        _observe(
            store,
            f"「{statement}わけちゃうよ」",
            source="person_said",
            statement=statement,
            direction="contradicts",
        )
    assert store.readings.track_record("kouta", "feeling") == (0, 3)
    after = _observe(store, "腕を組んだ", statement="寒がっている")
    assert 0.5 < after.confidence < before.confidence

    other_kind = _observe(store, "腕を組んだ", kind="want", statement="早く終わらせたい")
    other_person = _observe(store, "腕を組んだ", person_id="aki")
    assert other_kind.confidence == other_person.confidence == before.confidence


def test_an_update_names_a_reading_of_that_person(store):
    with pytest.raises(ValidationError):
        ReadingUpdate(kind="feeling")
    reading = _observe(store, "ため息をついた")
    with pytest.raises(ValueError, match="someone else"):
        _observe(store, "笑った", person_id="aki", reading_id=reading.id)


def test_a_failed_update_leaves_nothing_behind(store):
    with pytest.raises(ValueError, match="Unknown"):
        store.observe_person(
            person_id="kouta",
            observation="ため息",
            source="observed",
            updates=[
                ReadingUpdate(kind="feeling", statement="疲れている"),
                ReadingUpdate(reading_id="nope"),
            ],
        )
    assert store.list_readings(person_id="kouta") == []


def test_the_person_can_have_a_reading_deleted(store):
    reading = _observe(store, "ため息をついた")
    store.forget_reading(reading_id=reading.id)
    assert store.list_readings(person_id="kouta") == []
    assert store.db.fetchall("SELECT * FROM person_reading_evidence") == []


def test_the_person_can_decline_being_modelled(store):
    _observe(store, "ため息をついた")
    boundary = store.record_boundary(
        person_id="kouta",
        kind="privacy",
        rule="気持ちを推測しない",
        source_text="気持ちは推測せんといて",
        deny_actions=["model_mind"],
    )
    assert "evaluate_action" not in boundary["enforcement"]
    assert store.current_readings(person_id="kouta") == []
    with pytest.raises(ValueError, match="asked not"):
        _observe(store, "また、ため息")

    store.lift_boundary(boundary_id=boundary["boundary_id"], source_text="もうええよ")
    assert len(store.current_readings(person_id="kouta")) == 1


def test_inferred_preferences_reach_the_person_model_with_their_confidence(store):
    reading = _observe(store, "短文に返事が早い", kind="preference", statement="短い返事が好き")
    [preference] = store.get_person_model(person_id="kouta").salient_preferences
    assert (preference.source, preference.confidence) == ("inferred", reading.confidence)
    _observe(store, "「短いほうが助かる」", source="person_said", reading_id=reading.id)
    [preference] = store.get_person_model(person_id="kouta").salient_preferences
    assert preference.source == "explicit"
