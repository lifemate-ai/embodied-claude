"""The hook checks person-facing calls as they happen and leaves the rest alone."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from social_core import SocialDB, SocialEventCreate, utc_now

from boundary_mcp import hook
from boundary_mcp.store import BoundaryStore

ALWAYS_QUIET = '[global]\ntimezone = "Asia/Tokyo"\nquiet_hours = ["00:00-12:00", "12:00-00:00"]\n'
NEVER_QUIET = '[global]\ntimezone = "Asia/Tokyo"\nquiet_hours = []\n'


@pytest.fixture
def make_store(tmp_path: Path):
    stores = []

    def make(policy: str = NEVER_QUIET) -> BoundaryStore:
        path = tmp_path / "socialPolicy.toml"
        path.write_text(policy, encoding="utf-8")
        store = BoundaryStore(path=tmp_path / "social.db", policy_path=path)
        stores.append(store)
        return store

    yield make
    for store in stores:
        store.close()


def _call(store: BoundaryStore, tool: str, tool_input: dict | None = None) -> dict:
    output = hook.pre_tool_use({"tool_name": tool, "tool_input": tool_input or {}}, store)
    return (output or {}).get("hookSpecificOutput", {})


def _record_boundary(store: BoundaryStore, rule: str, deny_actions: list[str]) -> None:
    store._ensure_person("companion")
    with store.db.transaction() as connection:
        connection.execute(
            """
            INSERT INTO person_boundaries(
                boundary_id, person_id, kind, rule, source_text, created_at, deny_actions_json
            ) VALUES (?, 'companion', 'privacy', ?, ?, ?, ?)
            """,
            (f"boundary_{uuid.uuid4().hex[:6]}", rule, rule, utc_now(), json.dumps(deny_actions)),
        )


@pytest.mark.parametrize(
    "tool",
    ["Write", "Edit", "Bash", "mcp__Google_Calendar__create_event", "mcp__memory__remember"],
)
def test_ordinary_work_needs_no_declaration_and_is_not_limited(make_store, tool: str) -> None:
    store = make_store(ALWAYS_QUIET)
    for title in ("A", "B", "C"):
        assert _call(store, tool, {"title": title}) == {}


def test_speech_in_quiet_hours_is_denied_with_the_reason(make_store) -> None:
    output = _call(make_store(ALWAYS_QUIET), "mcp__tts__say", {"text": "おはよう"})
    assert output["permissionDecision"] == "deny"
    assert "quiet hours" in output["permissionDecisionReason"]


def test_permitted_speech_is_left_to_the_normal_permission_flow(make_store) -> None:
    assert _call(make_store(), "mcp__tts__say", {"text": "おはよう"}) == {}


@pytest.mark.parametrize(
    ("denied", "tool", "tool_input"),
    [
        ("see", "mcp__wifi-cam__see", {}),
        ("listen", "mcp__wifi-cam__listen", {"duration": 5}),
        ("camera_motion", "mcp__wifi-cam__look_left", {"degrees": 30}),
        ("post_image", "mcp__x-mcp__post_tweet", {"text": "空", "image_path": "/tmp/a.jpg"}),
    ],
)
def test_a_recorded_boundary_stops_the_matching_tool(
    make_store, denied: str, tool: str, tool_input: dict
) -> None:
    store = make_store()
    assert _call(store, tool, tool_input) == {}
    _record_boundary(store, "やめてほしい", [denied])
    output = _call(store, tool, tool_input)
    assert output["permissionDecision"] == "deny"
    assert "やめてほしい" in output["permissionDecisionReason"]


def test_a_free_text_boundary_is_quoted_not_enforced(make_store) -> None:
    store = make_store()
    _record_boundary(store, "仕事の話は週末にしない", [])
    output = _call(store, "mcp__tts__say", {"text": "おはよう"})
    assert "permissionDecision" not in output
    assert "仕事の話は週末にしない" in output["additionalContext"]


def test_answering_in_the_persons_own_words_is_not_a_repeat(make_store) -> None:
    store = make_store()
    for kind, expected in (("human_utterance", None), ("agent_utterance", "deny")):
        store.events.ingest(
            SocialEventCreate(
                ts=utc_now(),
                source="test",
                kind=kind,
                person_id="companion",
                confidence=1.0,
                payload_json={"text": "おはよう"},
            )
        )
        output = _call(store, "mcp__tts__say", {"text": "おはよう"})
        assert output.get("permissionDecision") == expected


def _run(tmp_path: Path, command: str, stdin: bytes, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "boundary_mcp.hook", command],
        input=stdin,
        capture_output=True,
        check=False,
        env={
            **os.environ,
            "SOCIAL_DB_PATH": str(tmp_path / "social.db"),
            "TMPDIR": str(tmp_path),
            "TEMP": str(tmp_path),
            "TMP": str(tmp_path),
            **env,
        },
    )


def test_prompts_are_recorded_every_time_but_heartbeats_are_not(tmp_path: Path) -> None:
    payload = json.dumps({"prompt": "うん", "session_id": "s"}, ensure_ascii=False).encode()
    for _ in range(2):
        result = _run(tmp_path, "user-prompt-submit", payload, HEARTBEAT="0")
        assert (result.returncode, result.stdout) == (0, b"")
    _run(tmp_path, "user-prompt-submit", payload, HEARTBEAT="1")
    db = SocialDB(tmp_path / "social.db")
    rows = db.fetchall("SELECT kind, person_id, payload_json FROM events")
    db.close()
    assert [(r["kind"], json.loads(r["payload_json"])["text"]) for r in rows] == [
        ("human_utterance", "うん")
    ] * 2


@pytest.mark.parametrize("stdin", [b"", b"not json", b"[]"])
def test_a_check_that_cannot_run_denies(tmp_path: Path, stdin: bytes) -> None:
    output = json.loads(_run(tmp_path, "pre-tool-use", stdin).stdout)["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    assert "could not run" in output["permissionDecisionReason"]


def test_heartbeat_continues_up_to_the_limit(tmp_path: Path) -> None:
    more = json.dumps({"last_assistant_message": "[CONTINUE: 日記を書く]"}).encode()
    assert _run(tmp_path, "stop", more, HEARTBEAT="0").stdout == b""
    env = {"HEARTBEAT": "1", "MAX_CONTINUES": "2"}
    outputs = [_run(tmp_path, "stop", more, **env).stdout for _ in range(3)]
    assert [json.loads(o)["decision"] if o else None for o in outputs] == ["block", "block", None]
    assert "日記を書く" in json.loads(outputs[0])["reason"]
