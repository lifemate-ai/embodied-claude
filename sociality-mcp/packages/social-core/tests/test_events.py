"""Tests for the shared event store."""

from social_core.db import SocialDB
from social_core.events import EventStore
from social_core.models import SocialEventCreate


def test_ingest_deduplicates_by_source_and_correlation_id(social_db):
    store = EventStore(social_db)
    event = SocialEventCreate(
        ts="2026-04-15T08:21:00+09:00",
        source="human_mcp",
        kind="human_utterance",
        person_id="kouta",
        correlation_id="abc123",
        confidence=0.98,
        payload={"text": "静かめで頼む"},
    )
    first = store.ingest(event)
    second = store.ingest(event)

    assert first.event_id == second.event_id
    rows = social_db.fetchall("SELECT COUNT(*) AS count FROM events")
    assert rows[0]["count"] == 1


def test_replay_orders_by_timestamp(social_db):
    store = EventStore(social_db)
    results = store.replay(
        [
            {
                "ts": "2026-04-15T08:22:00+09:00",
                "source": "manual",
                "kind": "touchpoint",
                "confidence": 0.7,
                "payload": {"text": "second"},
            },
            {
                "ts": "2026-04-15T08:21:00+09:00",
                "source": "manual",
                "kind": "touchpoint",
                "confidence": 0.7,
                "payload": {"text": "first"},
            },
        ]
    )

    assert [event.payload_json["text"] for event in results] == ["first", "second"]


def test_events_with_different_offsets_come_back_in_real_order(social_db):
    store = EventStore(social_db)
    for ts, text in (
        ("2026-04-15T13:00:00+09:00", "older"),  # 04:00Z
        ("2026-04-15T04:59:00+00:00", "newer"),
    ):
        store.ingest(
            SocialEventCreate(
                ts=ts, source="chat", kind="human_utterance", confidence=1.0,
                payload={"text": text},
            )
        )
    events = store.fetch_events()
    assert [event.payload_json["text"] for event in events] == ["newer", "older"]
    assert store.get_latest_timestamp() == "2026-04-15T04:59:00+00:00"


def test_migration_rewrites_stored_offsets_to_utc(temp_db_path):
    db = SocialDB(temp_db_path)
    db.execute("DELETE FROM schema_migrations WHERE name = '014_utc_timestamps'")
    for event_id, ts in (
        ("jst", "2026-04-15T01:30:00+09:00"),
        ("utc", "2026-04-15T04:59:00+00:00"),
        ("odd", "not a time"),
    ):
        db.execute(
            "INSERT INTO events(event_id, ts, source, kind, confidence, payload_json, created_at)"
            " VALUES (?, ?, 'chat', 'human_utterance', 1.0, '{}', '')",
            (event_id, ts),
        )
    db.close()

    db = SocialDB(temp_db_path)
    rows = {row["event_id"]: row["ts"] for row in db.fetchall("SELECT event_id, ts FROM events")}
    db.close()
    assert rows == {
        "jst": "2026-04-14T16:30:00+00:00",
        "utc": "2026-04-15T04:59:00+00:00",
        "odd": "not a time",
    }
