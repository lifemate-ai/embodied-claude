"""Tests for relationship abstractions."""

import pytest
from freezegun import freeze_time

from relationship_mcp.inference import suggest_followup_text
from relationship_mcp.store import RelationshipStore


def test_alias_matching_works(store):
    store.upsert_person(
        person_id="kouta",
        canonical_name="水島宏太",
        aliases=["こうちゃん", "宏太"],
        role="companion",
    )

    assert store.resolve_person_id("宏太") == "kouta"
    assert store.resolve_person_id("こうちゃん") == "kouta"


def test_commitments_survive_restart(tmp_path):
    db_path = tmp_path / "social.db"
    first = RelationshipStore(db_path)
    first.upsert_person(person_id="kouta", canonical_name="水島宏太", aliases=[], role="companion")
    created = first.create_commitment(
        person_id="kouta",
        text="remind about dentist tomorrow morning",
        due_at="2026-04-16T08:00:00+09:00",
        source="conversation",
    )
    first.close()

    second = RelationshipStore(db_path)
    model = second.get_person_model(person_id="kouta")
    second.close()

    assert any(commitment.id == created["commitment_id"] for commitment in model.active_commitments)


def test_repeated_mentions_of_future_task_create_open_loop(store):
    store.upsert_person(person_id="kouta", canonical_name="水島宏太", aliases=[], role="companion")
    store.ingest_interaction(
        person_id="kouta",
        channel="voice",
        direction="human_to_ai",
        text="明日の PR review 忘れんようにしたい",
        ts="2026-04-15T19:12:00+09:00",
    )
    store.ingest_interaction(
        person_id="kouta",
        channel="voice",
        direction="human_to_ai",
        text="PR review 明日やるの覚えといて",
        ts="2026-04-15T19:20:00+09:00",
    )
    loops = store.list_open_loops(person_id="kouta")

    assert len(loops) == 1
    assert loops[0].topic == "pr review"


def test_completed_commitment_disappears_from_active_list(store):
    store.upsert_person(person_id="kouta", canonical_name="水島宏太", aliases=[], role="companion")
    created = store.create_commitment(
        person_id="kouta",
        text="remind about dentist tomorrow morning",
        due_at="2026-04-16T08:00:00+09:00",
        source="conversation",
    )
    store.complete_commitment(created["commitment_id"])
    model = store.get_person_model(person_id="kouta")

    assert all(commitment.id != created["commitment_id"] for commitment in model.active_commitments)


@freeze_time("2026-04-15T10:30:00Z")
def test_person_model_stays_compact_and_followup_uses_same_day_disclosure(store):
    store.upsert_person(
        person_id="kouta", canonical_name="水島宏太", aliases=["こうちゃん"], role="companion"
    )
    store.record_boundary(
        person_id="kouta",
        kind="communication",
        rule="quiet_after_midnight",
        source_text="夜中は静かめで頼む",
    )
    store.ingest_interaction(
        person_id="kouta",
        channel="voice",
        direction="human_to_ai",
        text="今日は会議多くて疲れた",
        ts="2026-04-15T19:12:00+09:00",
    )
    model = store.get_person_model(person_id="kouta")
    suggestions = store.suggest_followup(person_id="kouta", context="evening_checkin")

    assert "今日は会議多くて疲れた" not in model.relationship_summary
    assert len(model.relationship_summary) < 120
    preference_texts = [pref.text for pref in model.salient_preferences]
    assert "prefers gentle brief nudges while working" in preference_texts
    for pref in model.salient_preferences:
        assert 0.0 <= pref.confidence <= 1.0
        assert pref.source in {"explicit", "inferred", "seeded"}
    boundary_pref = next(
        (p for p in model.salient_preferences if "nudges while working" in p.text), None
    )
    assert boundary_pref is not None
    assert boundary_pref.evidence  # evidence list must not be empty
    assert "会議多くて疲れた" in suggestions[0].text


STRESS = "今日は会議多くて疲れた"
BRANCHES = (("chat", STRESS), ("evening_checkin", None), ("chat", None))


def _suggestions(monkeypatch, tone):
    if tone is None:
        monkeypatch.delenv("RELATIONSHIP_TONE", raising=False)
    else:
        monkeypatch.setenv("RELATIONSHIP_TONE", tone)
    return [suggest_followup_text(context, stress) for context, stress in BRANCHES]


def test_default_tone_is_neutral(monkeypatch):
    """The package serves any agent, so no dialect is assumed (#173)."""
    assert _suggestions(monkeypatch, None) == _suggestions(monkeypatch, "neutral")


def test_kansai_tone_keeps_the_original_lines(monkeypatch):
    texts = [text for text, *_ in _suggestions(monkeypatch, "kansai")]

    assert texts == [
        "今日は会議多くて疲れたって言うてたけど、そのあと少しは落ち着いた？",
        "今日はだいぶ詰まってそうやったけど、少しは一息つけた？",
        "いま気になってること、続きある？",
    ]


def test_neutral_tone_has_no_dialect(monkeypatch):
    """A voice other than the original author's must not speak its dialect (#173)."""
    for text, *_ in _suggestions(monkeypatch, "neutral"):
        for marker in ("言うてた", "やった", "なってること"):
            assert marker not in text, text
    assert _suggestions(monkeypatch, "neutral")[0][0].startswith(STRESS)


def test_unknown_tone_falls_back_to_neutral(monkeypatch):
    assert _suggestions(monkeypatch, "klingon") == _suggestions(monkeypatch, "neutral")


def test_intent_and_topic_do_not_depend_on_the_tone(monkeypatch):
    expected = [
        ("check_in_after_stress", STRESS),
        ("evening_check_in", None),
        ("continue_open_thread", None),
    ]
    for tone in ("kansai", "neutral"):
        suggestions = _suggestions(monkeypatch, tone)
        assert [(intent, topic) for _, _, intent, topic in suggestions] == expected
        assert [reason for _, reason, _, _ in suggestions] == [
            reason for _, reason, _, _ in _suggestions(monkeypatch, "kansai")
        ]


def test_records_are_stamped_with_the_present(store):
    with freeze_time("2026-04-15T10:00:00Z"):
        store.create_commitment(person_id="kouta", text="x", due_at=None, source="chat")
        event = store.events.fetch_events(person_id="kouta")[0]
    assert event.ts == "2026-04-15T10:00:00+00:00"


def test_boundary_rejects_an_action_name_that_would_never_match(store):
    with pytest.raises(ValueError, match="voice"):
        store.record_boundary(
            person_id="kouta",
            kind="communication",
            rule="声をかけない",
            source_text="声かけんといて",
            deny_actions=["voice"],
        )


def test_boundary_reports_whether_it_is_enforced(store):
    base = {"person_id": "kouta", "kind": "communication", "source_text": "..."}
    reminder = store.record_boundary(**base, rule="仕事中は声をかけない")
    enforced = store.record_boundary(**base, rule="声をかけない", deny_actions=["say"])
    assert reminder["enforcement"].startswith("reminder only")
    assert "say" in enforced["enforcement"]


def test_lifted_boundary_leaves_the_person_model(store):
    created = store.record_boundary(
        person_id="kouta", kind="communication", rule="声をかけない", source_text="..."
    )
    store.lift_boundary(boundary_id=created["boundary_id"], source_text="もう話しかけてええよ")

    assert store.get_person_model(person_id="kouta").boundaries == []
    with pytest.raises(ValueError):
        store.lift_boundary(boundary_id=created["boundary_id"], source_text="again")
