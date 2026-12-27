"""compose_interaction_context — assemble a prompt-ready interaction frame."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from boundary_mcp.store import BoundaryStore
from joint_attention_mcp.store import JointAttentionStore
from relationship_mcp.schemas import PersonHypothesis
from relationship_mcp.store import RelationshipStore
from self_narrative_mcp.store import SelfNarrativeStore
from social_core import DEFAULT_POLICY_TIMEZONE, companion_id, local_view, utc_now
from social_state_mcp.store import SocialStateStore

from .desire_source import load_desire_snapshot
from .memory_adapter import (
    OrchestratorMemoryAdapter,
)
from .memory_adapter import (
    make_default_adapter as make_default_memory_adapter,
)
from .schemas import (
    AgentStateSummary,
    CommitmentSummary,
    ComposeInteractionContextInput,
    FollowupSuggestion,
    InteractionContext,
    OpenLoopSummary,
    RelevantMemoryRef,
    ResponseContract,
)
from .store import InteractionOrchestratorStore


def compose_interaction_context(
    payload: ComposeInteractionContextInput,
    *,
    social_state_store: SocialStateStore,
    relationship_store: RelationshipStore,
    joint_attention_store: JointAttentionStore,
    boundary_store: BoundaryStore,
    self_narrative_store: SelfNarrativeStore,
    orchestrator_store: InteractionOrchestratorStore,
    policy_timezone: str = DEFAULT_POLICY_TIMEZONE,
    memory_adapter: OrchestratorMemoryAdapter | None = None,
) -> InteractionContext:
    """Gather everything the next move needs into a single snapshot."""

    ts = utc_now()
    local = local_view(ts, policy_timezone)
    local_time_text = local.isoformat(timespec="seconds")
    current_field = _load_current_field(orchestrator_store)
    if payload.require_committed_field and current_field is None:
        raise RuntimeError(
            "high-level interaction planning requires a committed field in strict mode"
        )

    social_state = _call(
        social_state_store.get_social_state,
        window_seconds=900,
        person_id=payload.person_id,
        include_evidence=payload.include_private,
    )
    turn_taking_data = _infer_turn_taking(social_state_store, payload.person_id)

    person_model = None
    person_name = None
    open_loops: list[OpenLoopSummary] = []
    commitments: list[CommitmentSummary] = []
    followups: list[FollowupSuggestion] = []
    hypotheses: list[PersonHypothesis] = []
    if payload.person_id:
        person_model = _optional_dict(
            relationship_store, "get_person_model", person_id=payload.person_id
        )
        if person_model:
            person_name = person_model.get("canonical_name") or person_model.get("person_id")
        open_loops = [
            OpenLoopSummary(
                loop_id=item["id"],
                topic=item.get("topic", ""),
                status=item.get("status", ""),
                updated_at=item.get("updated_at"),
            )
            for item in _optional_list(
                relationship_store, "list_open_loops", person_id=payload.person_id
            )
        ]
        commitments = [
            CommitmentSummary(
                commitment_id=item["id"],
                text=item["text"],
                due_at=item.get("due_at"),
                status="active",
            )
            for item in (person_model or {}).get("active_commitments", [])
        ]
        followups = _collect_followups(relationship_store, payload.person_id, payload.user_text)
        # What we suppose about someone is not material for a public post.
        if payload.include_private and payload.channel != "x":
            hypotheses = _pick_hypotheses(
                relationship_store.current_hypotheses(person_id=payload.person_id)
            )

    self_summary_dict = _optional_dict(self_narrative_store, "get_self_summary")
    active_arcs = _optional_list(self_narrative_store, "list_active_arcs")
    latest_daybook = (self_summary_dict or {}).get("latest_daybook") if self_summary_dict else None

    desire_data = load_desire_snapshot() or {}
    dominant_desire = desire_data.get("dominant") if desire_data else None
    desires = desire_data.get("desires") or {}
    discomforts = desire_data.get("discomforts") or {}

    recent_experiences = orchestrator_store.recent_agent_experiences(
        person_id=payload.person_id, limit=5, include_private=payload.include_private
    )

    memory = memory_adapter or make_default_memory_adapter()
    relevant_memories = [
        RelevantMemoryRef(
            memory_id=hit.memory_id,
            content=hit.content,
            relevance=hit.relevance,
            use_policy=hit.use_policy,
            reason=hit.reason,
        )
        for hit in memory.recall_for_response(
            user_text=payload.user_text,
            person_id=payload.person_id,
            max_results=6,
            include_private=payload.include_private,
        )
    ]
    relevant_memories = _condition_memories_with_field(
        relevant_memories,
        current_field,
    )

    joint_focus = _optional_dict(
        joint_attention_store,
        "get_current_joint_focus",
        person_id=payload.person_id,
    )

    boundary_hints = _derive_boundary_hints(boundary_store, social_state, ts)

    quiet_mode = _call(
        boundary_store.get_quiet_mode_state, ts=ts
    )
    quiet_active = bool(getattr(quiet_mode, "active", False)) if quiet_mode else False

    response_contract = _pick_contract(
        person_id=payload.person_id,
        channel=payload.channel,
        quiet_active=quiet_active,
    )

    agent_state = AgentStateSummary(
        ts=ts,
        desires={str(k): float(v) for k, v in desires.items()},
        discomforts={str(k): float(v) for k, v in discomforts.items()},
        dominant_desire=dominant_desire,
        recent_experiences=recent_experiences,
        active_arcs=list(active_arcs),
        private_reflections=orchestrator_store.count_private_reflections(
            person_id=payload.person_id
        ),
        interpretation_shifts=orchestrator_store.count_interpretation_shifts(),
    )

    prompt_summary = _build_prompt_summary(
        local_time=local_time_text,
        person_id=payload.person_id,
        person_name=person_name,
        social_state=_to_plain(social_state),
        agent_state=agent_state,
        quiet_active=quiet_active,
        dominant_desire=dominant_desire,
        desires=desires,
        open_loops=open_loops,
        commitments=commitments,
        relevant_memories=relevant_memories,
        current_field=current_field,
    )

    compact_prompt_block = _compact_block(
        hypotheses=hypotheses,
        prompt_summary=prompt_summary,
        response_contract=response_contract,
        relevant_memories=relevant_memories,
        current_field_summary=(
            current_field.get("phenomenal_surface") if current_field else None
        ),
        max_chars=payload.max_chars,
    )

    return InteractionContext(
        ts=ts,
        local_time=local_time_text,
        timezone=policy_timezone,
        person_id=payload.person_id,
        person_name=person_name,
        social_state=_to_plain(social_state) or {},
        turn_taking=turn_taking_data,
        boundary_hints=boundary_hints,
        person_model=person_model,
        open_loops=open_loops,
        commitments_due=commitments,
        person_hypotheses=hypotheses,
        suggested_followups=followups,
        self_summary=self_summary_dict,
        active_arcs=list(active_arcs),
        latest_daybook=latest_daybook,
        desire_state=desire_data or None,
        agent_state=agent_state,
        relevant_memories=relevant_memories,
        recent_experiences=recent_experiences,
        joint_focus=joint_focus,
        current_scene_summary=(
            (joint_focus or {}).get("current_scene_summary") if joint_focus else None
        ),
        current_field_id=current_field.get("field_id") if current_field else None,
        current_field_summary=(
            current_field.get("phenomenal_surface") if current_field else None
        ),
        current_field_focus_ref=(
            current_field.get("focal_content_ref") if current_field else None
        ),
        current_field_mode=current_field.get("reality_mode") if current_field else None,
        field_compatibility_mode=current_field is None,
        response_contract=response_contract,
        prompt_summary=prompt_summary,
        compact_prompt_block=compact_prompt_block,
    )


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------


def _call(fn, **kwargs):
    try:
        return fn(**kwargs) if kwargs else fn()
    except Exception:
        return None


def _optional_dict(store: Any, method: str, **kwargs) -> dict[str, Any] | None:
    fn = getattr(store, method, None)
    if fn is None:
        return None
    try:
        result = fn(**kwargs) if kwargs else fn()
    except Exception:
        return None
    return _to_plain(result)


def _optional_list(store: Any, method: str, **kwargs) -> list[dict[str, Any]]:
    fn = getattr(store, method, None)
    if fn is None:
        return []
    try:
        result = fn(**kwargs) if kwargs else fn()
    except Exception:
        return []
    if result is None:
        return []
    plain = _to_plain(result)
    if isinstance(plain, list):
        return [item if isinstance(item, dict) else {"value": item} for item in plain]
    if isinstance(plain, dict):
        # Some stores return {"items": [...]} shapes.
        items = plain.get("items") or plain.get("open_loops") or plain.get("results")
        if isinstance(items, list):
            return [item if isinstance(item, dict) else {"value": item} for item in items]
    return []


def _to_plain(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    return value


def _infer_turn_taking(
    social_state_store: SocialStateStore, person_id: str | None
) -> dict[str, Any]:
    """Call get_turn_taking_state if the store exposes it, else return idle."""

    fn = getattr(social_state_store, "get_turn_taking_state", None)
    if fn is not None:
        try:
            result = fn(person_id=person_id) if person_id else fn()
        except TypeError:
            try:
                result = fn()
            except Exception:
                return {"state": "hold", "confidence": 0.5}
        except Exception:
            return {"state": "hold", "confidence": 0.5}
        return _to_plain(result) or {"state": "hold", "confidence": 0.5}
    return {"state": "hold", "confidence": 0.5}


def _collect_followups(
    relationship_store: RelationshipStore, person_id: str, user_text: str | None
) -> list[FollowupSuggestion]:
    fn = getattr(relationship_store, "suggest_followup", None)
    if fn is None:
        return []
    try:
        raw = fn(person_id=person_id, context=user_text)
    except TypeError:
        try:
            raw = fn(person_id=person_id)
        except Exception:
            return []
    except Exception:
        return []
    plain = _to_plain(raw)
    items: list[dict[str, Any]] = []
    if isinstance(plain, list):
        items = [item for item in plain if isinstance(item, dict)]
    elif isinstance(plain, dict):
        seq = plain.get("suggestions") or plain.get("items") or []
        if isinstance(seq, list):
            items = [item for item in seq if isinstance(item, dict)]
    return [
        FollowupSuggestion(
            text=str(item.get("text") or item.get("suggestion") or ""),
            reason=item.get("reason"),
            intent=item.get("intent"),
            topic=item.get("topic"),
        )
        for item in items
        if item.get("text") or item.get("suggestion")
    ]


def _derive_boundary_hints(
    boundary_store: BoundaryStore, social_state: Any, ts: str
) -> list[str]:
    hints: list[str] = []
    plain = _to_plain(social_state) or {}
    availability = plain.get("availability")
    if availability == "do_not_interrupt":
        hints.append("current context signals do_not_interrupt")
    if availability == "maybe_interruptible":
        hints.append("availability is ambivalent; prefer bounded replies")
    if plain.get("interaction_phase") == "quiet_focus":
        hints.append("recent quiet request — avoid nudges")
    quiet_mode = _call(boundary_store.get_quiet_mode_state, ts=ts)
    if quiet_mode and getattr(quiet_mode, "active", False):
        hints.append("policy quiet hours are active — prefer private/non-voice actions")
    return hints


def _pick_contract(
    *, person_id: str | None, channel: str, quiet_active: bool
) -> ResponseContract:
    base = ResponseContract()
    # Contract for the configured primary companion (COMPANION_ID); everyone
    # else gets the neutral default above.
    if person_id == companion_id():
        base = ResponseContract(
            treat_user_as="high-context technical partner",
            avoid=[
                "generic reassurance",
                "beginner tutorial unless explicitly requested",
                "pretending to remember unsupported facts",
                "over-explaining already-established premises",
            ],
            prefer=[
                "direct technical framing",
                "relationship-aware specificity",
                "one clear implementation path",
                "explicit uncertainty when memory or evidence is weak",
            ],
            initiative_policy="bounded",
            max_clarifying_questions=1,
        )
    if channel == "autonomous":
        base = base.model_copy(
            update={
                "initiative_policy": "bounded",
                "avoid": list(base.avoid)
                + ["public posting without review", "loud voice during quiet hours"],
                "max_clarifying_questions": 0,
            }
        )
    if quiet_active:
        base = base.model_copy(
            update={
                "prefer": list(base.prefer)
                + [
                    "private written reflection over spoken output",
                    "actions the human can read later, not interrupt on",
                ],
            }
        )
    return base


def _build_prompt_summary(
    *,
    local_time: str,
    person_id: str | None,
    person_name: str | None,
    social_state: dict[str, Any] | None,
    agent_state: AgentStateSummary,
    quiet_active: bool,
    dominant_desire: str | None,
    desires: dict[str, Any],
    open_loops: list[OpenLoopSummary],
    commitments: list[CommitmentSummary],
    relevant_memories: list[RelevantMemoryRef],
    current_field: dict[str, Any] | None,
) -> str:
    social = social_state or {}
    availability = social.get("availability", "unknown")
    activity = social.get("activity", "unknown")
    phase = social.get("interaction_phase", "idle")
    who = person_name or person_id or "the current person"
    desire_text = ""
    if dominant_desire:
        lvl = desires.get(dominant_desire)
        if isinstance(lvl, (int, float)):
            desire_text = f"Dominant pull: {dominant_desire} ({lvl:.2f})."
        else:
            desire_text = f"Dominant pull: {dominant_desire}."
    open_loop_text = (
        f"Open loops: {', '.join(loop.topic for loop in open_loops[:3])}."
        if open_loops
        else "No tracked open loops."
    )
    commitment_text = (
        "Active commitments: "
        + ", ".join(
            f"{item.text} (due {item.due_at})" if item.due_at else item.text
            for item in commitments[:3]
        )
        + "."
        if commitments
        else "No active commitments."
    )
    quiet_text = (
        "Policy quiet hours are ACTIVE — prefer private, non-voice, non-interruptive moves."
        if quiet_active
        else "Policy quiet hours are NOT active."
    )
    memory_text = (
        f"Relevant memories: {len(relevant_memories)} (mentionable: "
        f"{sum(1 for m in relevant_memories if m.use_policy == 'mentionable')})."
        if relevant_memories
        else "Relevant memories: none surfaced."
    )
    field_text = (
        f"Committed field: {current_field.get('field_id')} "
        f"focus={current_field.get('focal_content_ref')} "
        f"mode={current_field.get('reality_mode')}."
        if current_field
        else "Committed field unavailable; compatibility mode."
    )
    return (
        f"Now {local_time} • {who} seems {availability}, {activity}, phase={phase}. "
        f"{desire_text} {open_loop_text} {commitment_text} {quiet_text} {memory_text} {field_text} "
        f"Recent agent experiences: {len(agent_state.recent_experiences)}; "
        f"interpretation_shifts so far: {agent_state.interpretation_shifts}."
    ).strip()


def _pick_hypotheses(items: list[PersonHypothesis]) -> list[PersonHypothesis]:
    """The latest few of each status, so old denials do not crowd out open guesses."""

    return [
        item
        for status in ("open", "confirmed", "refuted")
        for item in [entry for entry in items if entry.status == status][:3]
    ]


def _hypothesis_line(item: PersonHypothesis) -> str:
    if item.status == "confirmed":
        return f"[they said so] {item.statement}"
    if item.status == "refuted":
        return f"[wrong, do not assume again] {item.statement}"
    return (
        f"[guess {item.id}, {item.kind}] {item.statement} "
        f"| or: {item.alternative} | wrong if: {item.wrong_if}"
    )


def _compact_block(
    *,
    hypotheses: list[PersonHypothesis],
    prompt_summary: str,
    response_contract: ResponseContract,
    relevant_memories: list[RelevantMemoryRef],
    current_field_summary: str | None,
    max_chars: int,
) -> str:
    contract_lines = [f"treat_user_as: {response_contract.treat_user_as}"]
    if response_contract.avoid:
        contract_lines.append("avoid: " + "; ".join(response_contract.avoid[:4]))
    if response_contract.prefer:
        contract_lines.append("prefer: " + "; ".join(response_contract.prefer[:4]))
    contract_lines.append(
        f"initiative: {response_contract.initiative_policy}, "
        f"max_clarifying={response_contract.max_clarifying_questions}"
    )
    memory_lines: list[str] = []
    mentionable = [m for m in relevant_memories if m.use_policy == "mentionable"]
    background = [m for m in relevant_memories if m.use_policy == "background_only"]
    for m in mentionable[:3]:
        snippet = m.content[:120] + ("…" if len(m.content) > 120 else "")
        memory_lines.append(f"[mentionable r={m.relevance:.2f}] {snippet}")
    for m in background[:2]:
        snippet = m.content[:80] + ("…" if len(m.content) > 80 else "")
        memory_lines.append(f"[background r={m.relevance:.2f}] {snippet}")

    sections = [
        "[interaction_context]",
        prompt_summary,
        "[response_contract]",
        *contract_lines,
    ]
    if hypotheses:
        sections.append("[guesses_about_them]")
        sections.extend(_hypothesis_line(item) for item in hypotheses)
    if memory_lines:
        sections.append("[relevant_memories]")
        sections.extend(memory_lines)
    if current_field_summary:
        sections.append("[current_field]")
        sections.append(current_field_summary)
    block = "\n".join(sections)
    if len(block) > max_chars:
        block = block[: max_chars - 1].rstrip() + "…"
    return block


def _load_current_field(
    orchestrator_store: InteractionOrchestratorStore,
) -> dict[str, Any] | None:
    try:
        row = orchestrator_store.db.fetchone(
            """
            SELECT ef.field_id, ef.focal_content_ref, ef.reality_mode,
                   ef.phenomenal_surface, ef.epistemic_trace_json
            FROM field_runtime_state fr
            JOIN enacted_fields ef ON ef.field_id = fr.current_field_id
            WHERE fr.owner_id = 'self' AND ef.status = 'COMMITTED'
            """
        )
    except sqlite3.OperationalError:
        # Older social-core installations remain valid in compatibility mode.
        return None
    if row is None:
        return None
    trace: dict[str, Any] = {}
    try:
        trace = json.loads(row["epistemic_trace_json"] or "{}")
    except json.JSONDecodeError:
        pass
    return {
        "field_id": row["field_id"],
        "focal_content_ref": row["focal_content_ref"],
        "reality_mode": row["reality_mode"],
        "phenomenal_surface": row["phenomenal_surface"],
        "focal_summary": trace.get("focal_summary", ""),
    }


def _condition_memories_with_field(
    memories: list[RelevantMemoryRef],
    current_field: dict[str, Any] | None,
) -> list[RelevantMemoryRef]:
    if not current_field:
        return memories
    focus = " ".join(
        str(current_field.get(key) or "")
        for key in ("focal_content_ref", "focal_summary")
    )
    focus_tokens = _tokens(focus)
    ranked: list[tuple[float, RelevantMemoryRef]] = []
    for memory in memories:
        memory_tokens = _tokens(memory.content)
        overlap = (
            len(focus_tokens & memory_tokens) / len(focus_tokens)
            if focus_tokens
            else 0.0
        )
        conditioned = min(1.0, memory.relevance + 0.35 * overlap)
        reason = memory.reason or ""
        if overlap:
            reason = (reason + "; " if reason else "") + "conditioned by committed field"
        ranked.append(
            (
                conditioned,
                memory.model_copy(update={"relevance": conditioned, "reason": reason or None}),
            )
        )
    return [
        item
        for _, item in sorted(
            ranked,
            key=lambda pair: (-pair[0], pair[1].memory_id or pair[1].content),
        )
    ]


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[\w-]+", text.lower())
        if len(token) > 2
    }
