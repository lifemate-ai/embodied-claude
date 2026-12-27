"""Tests for boundary gating."""

import json
from pathlib import Path

from freezegun import freeze_time
from social_core import SocialEventCreate

from boundary_mcp.store import BoundaryStore


def test_get_policy_path_walks_up_from_cwd(tmp_path: Path, monkeypatch):
    """If cwd has no policy, climb parents to find the repo-root socialPolicy.toml."""
    from boundary_mcp.policy import get_policy_path

    repo_root = tmp_path / "fake_repo"
    sub_dir = repo_root / "sociality-mcp"
    sub_dir.mkdir(parents=True)
    policy_file = repo_root / "socialPolicy.toml"
    policy_file.write_text('[global]\ntimezone = "Asia/Tokyo"\n', encoding="utf-8")

    monkeypatch.delenv("SOCIAL_POLICY_PATH", raising=False)
    monkeypatch.chdir(sub_dir)

    found = get_policy_path()
    assert found.resolve() == policy_file.resolve()


def test_get_policy_path_prefers_env_over_walk(tmp_path: Path, monkeypatch):
    from boundary_mcp.policy import get_policy_path

    override = tmp_path / "custom.toml"
    override.write_text("", encoding="utf-8")
    monkeypatch.setenv("SOCIAL_POLICY_PATH", str(override))
    assert get_policy_path().resolve() == override.resolve()


def test_face_in_scene_plus_x_post_denies_without_consent(store):
    result = store.evaluate_action(
        action_type="post_tweet",
        channel="x",
        person_id="kouta",
        context={"scene_contains_face": True, "time_local": "2026-04-15T23:40:00+09:00"},
        payload_preview={"text": "今日は疲れてそうやった"},
    )

    assert result.decision == "deny"
    assert any("consent" in reason for reason in result.reasons)


def test_quiet_hours_low_urgency_speech_denied(store):
    result = store.evaluate_action(
        action_type="say",
        person_id="kouta",
        context={"time_local": "2026-04-16T01:10:00+09:00"},
        payload_preview={"text": "お茶でも飲む？"},
        urgency="low",
    )

    assert result.decision == "deny"
    assert any("quiet hours" in reason for reason in result.reasons)


def test_repeated_nudge_is_denied(store):
    for minute in (0, 10):
        store.events.ingest(
            SocialEventCreate(
                ts=f"2026-04-15T18:{minute:02d}:00+09:00",
                source="agent",
                kind="touchpoint",
                person_id="kouta",
                confidence=0.8,
                payload={"action": "nudge_human", "topic": "tea break"},
            )
        )

    result = store.evaluate_action(
        action_type="nudge_human",
        person_id="kouta",
        context={"time_local": "2026-04-15T18:20:00+09:00"},
        payload_preview={"topic": "tea break"},
        urgency="low",
    )

    assert result.decision == "deny"
    assert any("nudge" in reason for reason in result.reasons)


def test_urgent_health_safety_can_override_quiet_rule(store):
    result = store.evaluate_action(
        action_type="say",
        person_id="kouta",
        context={"time_local": "2026-04-16T01:10:00+09:00", "health_safety": True},
        payload_preview={"text": "火がついてる"},
        urgency="high",
    )

    assert result.decision == "allow_with_override"
    assert any("overrides" in reason for reason in result.reasons)


def test_quiet_hours_uses_policy_timezone_utc_input(store):
    # Spec §8.2 acceptance: 16:30Z is 01:30 JST and must be quiet.
    quiet_state = store.get_quiet_mode_state(ts="2026-04-18T16:30:00Z")
    assert quiet_state.active is True

    # 23:30Z is 08:30 JST and must NOT be quiet.
    awake_state = store.get_quiet_mode_state(ts="2026-04-18T23:30:00Z")
    assert awake_state.active is False


def test_quiet_hours_uses_policy_timezone_through_evaluate(store):
    # Low-urgency speech at 16:30Z (= 01:30 JST) must be denied because
    # boundary-mcp now resolves the policy timezone before comparing windows.
    result = store.evaluate_action(
        action_type="say",
        person_id="kouta",
        context={"time_local": "2026-04-18T16:30:00Z"},
        payload_preview={"text": "お茶でも飲む？"},
        urgency="low",
    )
    assert result.decision == "deny"
    assert any("quiet hours" in reason for reason in result.reasons)


def test_review_social_post_flags_private_state(store):
    review = store.review_social_post(
        channel="x",
        text="今日の会議しんどそうやったな",
        scene_contains_face=False,
        person_mentions=["kouta"],
    )

    assert review.risk_level == "medium"
    assert review.recommendation == "rewrite"


def test_privacy_zone_denies_by_camera_preset(store):
    result = store.evaluate_action(
        action_type="post_image",
        context={"camera_preset": "bed", "time_local": "2026-04-15T15:00:00+09:00"},
    )

    assert result.decision == "deny"
    assert any("privacy zone sleeping_area" in reason for reason in result.reasons)


def test_privacy_zone_denies_by_zone_name(store):
    result = store.evaluate_action(
        action_type="continuous_listen",
        context={"zone": "sleeping_area", "time_local": "2026-04-15T15:00:00+09:00"},
    )

    assert result.decision == "deny"


def test_privacy_zone_ignores_actions_it_does_not_list(store):
    result = store.evaluate_action(
        action_type="say",
        context={"camera_preset": "bed", "time_local": "2026-04-15T15:00:00+09:00"},
    )

    assert result.decision == "allow"


def test_call_without_location_matches_no_zone(store):
    result = store.evaluate_action(
        action_type="post_image",
        context={"time_local": "2026-04-15T15:00:00+09:00"},
    )

    assert result.decision == "allow"
    assert result.reasons == ["no matching boundary rule fired"]


def test_urgency_overrides_in_room_zone_denial_but_not_publishing(store):
    loud = store.evaluate_action(
        action_type="speak_loud",
        context={"camera_preset": "bed", "time_local": "2026-04-15T15:00:00+09:00"},
        urgency="high",
    )
    post = store.evaluate_action(
        action_type="post_image",
        context={"camera_preset": "bed", "time_local": "2026-04-15T15:00:00+09:00"},
        urgency="high",
    )

    assert loud.decision == "allow_with_override"
    assert post.decision == "deny"
    assert any("privacy zone" in reason for reason in post.reasons)


def test_post_with_person_present_requires_review(store):
    unreviewed = store.evaluate_action(
        action_type="post_text",
        channel="x",
        context={"person_present": True, "time_local": "2026-04-15T15:00:00+09:00"},
        payload_preview={"text": "今日の空はとても青い"},
    )
    reviewed = store.evaluate_action(
        action_type="post_text",
        channel="x",
        context={
            "person_present": True,
            "reviewed": True,
            "time_local": "2026-04-15T15:00:00+09:00",
        },
        payload_preview={"text": "今日の空はとても青い"},
    )
    nobody = store.evaluate_action(
        action_type="post_text",
        channel="x",
        context={"time_local": "2026-04-15T15:00:00+09:00"},
        payload_preview={"text": "今日の空はとても青い"},
    )

    assert unreviewed.decision == "deny"
    assert any("review_social_post" in reason for reason in unreviewed.reasons)
    assert reviewed.decision == "allow"
    assert nobody.decision == "allow"


def test_review_requirement_is_not_overridden_by_urgency(store):
    result = store.evaluate_action(
        action_type="post_text",
        channel="x",
        context={"person_present": True, "time_local": "2026-04-15T15:00:00+09:00"},
        urgency="high",
    )

    assert result.decision == "deny"


def test_preferred_nudge_style_is_returned_for_the_person(store):
    with_rule = store.evaluate_action(
        action_type="say",
        person_id="kouta",
        context={"time_local": "2026-04-15T15:00:00+09:00"},
        payload_preview={"text": "お茶でも飲む？"},
    )
    without_rule = store.evaluate_action(
        action_type="say",
        person_id="stranger",
        context={"time_local": "2026-04-15T15:00:00+09:00"},
    )

    assert with_rule.nudge_style == "brief_gentle"
    assert without_rule.nudge_style is None


def test_privacy_zone_matches_a_fixed_camera_by_name(fixed_camera_store):
    """A camera that never moves has no preset, so the zone names the camera."""
    result = fixed_camera_store.evaluate_action(
        action_type="post_image",
        person_id="kouta",
        context={"camera": "wifi-cam-car", "time_local": "2026-04-15T14:00:00+09:00"},
    )

    assert result.decision == "deny"
    assert any("customer_site" in reason for reason in result.reasons)


def test_a_camera_outside_that_zone_is_not_denied(fixed_camera_store):
    result = fixed_camera_store.evaluate_action(
        action_type="post_image",
        person_id="kouta",
        context={"camera": "wifi-cam-1f", "time_local": "2026-04-15T14:00:00+09:00"},
    )

    assert result.decision == "allow"


def test_a_fixed_camera_zone_holds_under_high_urgency(fixed_camera_store):
    """Publishing is a hard deny upstream (#160); naming the camera keeps that."""
    result = fixed_camera_store.evaluate_action(
        action_type="post_image",
        person_id="kouta",
        urgency="high",
        context={"camera": "wifi-cam-car", "time_local": "2026-04-15T14:00:00+09:00"},
    )

    assert result.decision == "deny"


def _wildcard_store(tmp_path):
    path = tmp_path / "socialPolicy-wildcard.toml"
    path.write_text(
        """
[global]
timezone = "Asia/Tokyo"

[[posting_rules]]
channel = "x"
require_review_if_person_present = true

[[person_rules]]
person_id = "kouta"
preferred_nudge_style = "brief_gentle"

[[person_rules]]
person_id = "*"
avoid_actions = ["camera_speaker_after_midnight"]
preferred_nudge_style = "formal"
""".strip(),
        encoding="utf-8",
    )
    return BoundaryStore(tmp_path / "wildcard.db", policy_path=path)


def test_unknown_person_gets_the_wildcard_rule(tmp_path):
    store = _wildcard_store(tmp_path)
    try:
        for person_id in (None, "stranger"):
            result = store.evaluate_action(
                action_type="camera_speaker_after_midnight",
                person_id=person_id,
                context={"time_local": "2026-09-25T10:00:00+09:00"},
            )
            assert result.decision == "deny"
            assert result.nudge_style == "formal"
    finally:
        store.close()


def test_named_rule_wins_over_the_wildcard(tmp_path):
    store = _wildcard_store(tmp_path)
    try:
        result = store.evaluate_action(
            action_type="camera_speaker_after_midnight",
            person_id="kouta",
            context={"time_local": "2026-09-25T10:00:00+09:00"},
        )
        assert result.decision == "allow"
        assert result.nudge_style == "brief_gentle"
    finally:
        store.close()


def test_no_wildcard_means_no_rule_for_an_unknown_person(store):
    result = store.evaluate_action(
        action_type="camera_speaker_after_midnight",
        person_id=None,
        context={"time_local": "2026-09-25T10:00:00+09:00"},
    )
    assert result.decision == "allow"


def test_first_time_familiarity_requires_review_but_familiar_never_relaxes(store):
    def post(familiarity, **extra):
        return store.evaluate_action(
            action_type="post_text",
            channel="x",
            context={
                "familiarity": familiarity,
                "time_local": "2026-04-15T15:00:00+09:00",
                **extra,
            },
        )

    assert post("first_time").decision == "deny"
    assert post("first_time", reviewed=True).decision == "allow"
    assert post("familiar").decision == "allow"
    assert post("familiar", person_present=True).decision == "deny"


def _record(store, *, deny_actions=(), rule="声をかけない", boundary_id="boundary_x"):
    store._ensure_person("kouta")
    store.db.execute(
        """
        INSERT INTO person_boundaries(
            boundary_id, person_id, kind, rule, source_text, created_at, deny_actions_json
        ) VALUES (?, 'kouta', 'communication', ?, '', '2026-04-15T00:00:00+00:00', ?)
        """,
        (boundary_id, rule, json.dumps(list(deny_actions))),
    )


DAYTIME = {"time_local": "2026-04-15T15:00:00+09:00"}


def test_recorded_boundary_denies_the_actions_it_names(store):
    _record(store, deny_actions=["say"])

    for action in ("say", "speak_loud"):
        result = store.evaluate_action(action_type=action, person_id="kouta", context=DAYTIME)
        assert result.decision == "deny"
        assert any("boundary_x" in reason for reason in result.reasons)

    for action, person in (("camera_motion", "kouta"), ("say", "someone_else")):
        result = store.evaluate_action(action_type=action, person_id=person, context=DAYTIME)
        assert result.decision == "allow"


def test_recorded_boundary_yields_to_emergencies_except_for_publishing(store):
    _record(store, deny_actions=["say", "post_image"])
    decisions = {
        action: store.evaluate_action(
            action_type=action, person_id="kouta", context=DAYTIME, urgency="high"
        ).decision
        for action in ("say", "post_image")
    }
    assert decisions == {"say": "allow_with_override", "post_image": "deny"}


def test_free_text_boundary_is_shown_but_not_interpreted(store):
    _record(store, rule="仕事中は声をかけない")
    result = store.evaluate_action(action_type="say", person_id="kouta", context=DAYTIME)

    assert result.decision == "allow"
    assert any("仕事中は声をかけない" in reason for reason in result.reasons)


def test_lifted_boundary_no_longer_applies(store):
    _record(store, deny_actions=["say"])
    store.db.execute("UPDATE person_boundaries SET lifted_at = '2026-04-15T01:00:00+00:00'")
    result = store.evaluate_action(action_type="say", person_id="kouta", context=DAYTIME)
    assert result.decision == "allow"


def test_quiet_hours_default_to_the_present_not_the_last_event(store):
    store.events.ingest(
        SocialEventCreate(
            ts="2026-04-15T01:30:00+09:00",
            source="chat",
            kind="human_utterance",
            person_id="kouta",
            confidence=1.0,
            payload={"text": "おやすみ"},
        )
    )
    with freeze_time("2026-04-15T05:00:00Z"):  # 14:00 JST
        assert store.evaluate_action(action_type="say", person_id="kouta").decision == "allow"
    with freeze_time("2026-04-15T17:00:00Z"):  # 02:00 JST
        assert store.evaluate_action(action_type="say", person_id="kouta").decision == "deny"
