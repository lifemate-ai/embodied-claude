"""Claude Code hooks: check person-facing tool calls, log prompts, chain heartbeats.

Nothing is declared in advance. PreToolUse looks at the call Claude Code is
about to make and evaluates it against the policy, consents and recorded
boundaries. Tools that are not in ``PERSON_FACING_TOOLS`` never reach a rule.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

from social_core import EventStore, SocialDB, SocialEventCreate, companion_id, utc_now

from .store import BoundaryStore

# Keep in step with the PreToolUse matcher in .claude/settings.json; a tool
# missing from the matcher is not checked (tests/test_uv_workspace.py).
PERSON_FACING_TOOLS: tuple[tuple[str, str, str], ...] = (
    (r"say|speak", "say", "voice"),
    (r"post_(tweet|text|image|video)|tweet|repost", "post_tweet", "x"),
    (r"(notify|nudge)(_.*)?", "nudge_human", "notification"),
    (r"((right_eye|both_eyes)_)?look_.*|camera_go_to_preset|align_eyes", "camera_motion", "camera"),
    (r"see(_right|_both)?", "see", "camera"),
    (r"listen", "listen", "microphone"),
)

NO_RULE_FIRED = "no matching boundary rule fired"


def classify(tool_name: str, tool_input: dict[str, Any]) -> tuple[list[str], str | None]:
    """Return the policy actions a call amounts to, and its channel."""

    if not tool_name.startswith("mcp__"):
        return [], None
    leaf = tool_name.rsplit("__", 1)[-1].lower()
    for pattern, action, channel in PERSON_FACING_TOOLS:
        if not re.fullmatch(pattern, leaf):
            continue
        actions = [action]
        if channel == "x":
            if leaf.startswith("post_") and leaf != action:
                actions.append(leaf)
            if tool_input.get("image_path") and "post_image" not in actions:
                actions.append("post_image")
        return actions, channel
    return [], None


def pre_tool_use(payload: dict[str, Any], store: BoundaryStore) -> dict[str, Any] | None:
    """Deny a call a rule forbids; otherwise leave the normal permission flow alone."""

    tool_input = payload.get("tool_input")
    tool_input = tool_input if isinstance(tool_input, dict) else {}
    actions, channel = classify(str(payload.get("tool_name") or ""), tool_input)
    notes: list[str] = []
    for action in actions:
        result = store.evaluate_action(
            action_type=action,
            channel=channel,
            person_id=companion_id(),
            context={"camera_preset": tool_input.get("preset_id")},
            payload_preview=tool_input,
            urgency=str(tool_input.get("urgency") or "low"),
        )
        reasons = [reason for reason in result.reasons if reason != NO_RULE_FIRED]
        if result.decision == "deny":
            text = "; ".join(reasons)
            if result.safer_alternatives:
                text += ". Instead: " + "; ".join(result.safer_alternatives)
            return _deny(text)
        notes.extend(reason for reason in reasons if reason not in notes)
    if not notes:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "additionalContext": "; ".join(notes),
        }
    }


def user_prompt_submit(payload: dict[str, Any], db: SocialDB) -> None:
    """Record what the person said, so social state knows they spoke."""

    prompt = str(payload.get("prompt") or "")
    if not prompt.strip() or os.getenv("HEARTBEAT") == "1":
        return
    EventStore(db).ingest(
        SocialEventCreate(
            ts=utc_now(),
            source="prompt_hook",
            kind="human_utterance",
            person_id=companion_id(),
            session_id=payload.get("session_id"),
            # One per prompt: the same words said twice are two utterances.
            correlation_id=f"prompt:{uuid.uuid4().hex}",
            confidence=1.0,
            payload_json={"text": prompt},
        )
    )


def stop(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Extend a heartbeat turn that ended with ``[CONTINUE: reason]``."""

    if os.getenv("HEARTBEAT") != "1":
        return None
    counter = Path(tempfile.gettempdir()) / "heartbeat-continue-counter"
    message = str(payload.get("last_assistant_message") or "")
    match = re.search(r"\[CONTINUE:\s*(.+?)\]", message)
    try:
        count = int(counter.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        count = 0
    try:
        maximum = max(0, int(os.getenv("MAX_CONTINUES", "3")))
    except ValueError:
        maximum = 3
    if "[DONE]" in message or match is None or count >= maximum:
        counter.unlink(missing_ok=True)
        return None
    counter.write_text(str(count + 1), encoding="utf-8")
    return {
        "decision": "block",
        "reason": f"Continue heartbeat work ({count + 1}/{maximum}): {match.group(1).strip()}",
    }


def _deny(reason: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def _run(command: str) -> dict[str, Any] | None:
    # Hook pipes carry UTF-8 whatever the console code page is (#152).
    payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("hook input is not a JSON object")
    if command == "stop":
        return stop(payload)
    db = SocialDB()
    try:
        if command == "pre-tool-use":
            return pre_tool_use(payload, BoundaryStore(db=db))
        user_prompt_submit(payload, db)
        return None
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="boundary-hook")
    parser.add_argument("command", choices=("user-prompt-submit", "pre-tool-use", "stop"))
    command = parser.parse_args().command
    try:
        output = _run(command)
    except Exception as exc:
        if command != "pre-tool-use":
            print(f"boundary-hook {command}: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        # The matcher only sends person-facing calls here, so a check that
        # could not run holds back speech or a post, not ordinary work.
        output = _deny(f"boundary check could not run: {exc}")
    if output is not None:
        sys.stdout.buffer.write(json.dumps(output, ensure_ascii=False).encode("utf-8") + b"\n")


if __name__ == "__main__":
    main()
