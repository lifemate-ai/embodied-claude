# Sociality v0.3

Sociality is a closed interaction loop, not a bag of independent tools. The
context used for one response and the experience recorded after it become
inputs to the next response.

## One Interaction

### 1. Compose before deciding

Call `compose_interaction_context_tool` with the current person, channel, and
user text. For autonomous activity, pass an `autonomous_trigger` instead of
inventing a user utterance.

The result combines:

- social and turn-taking state;
- the person and relationship model;
- commitments and open loops;
- current desires and narrative arcs;
- recent agent experiences;
- relevant memories; and
- a response contract with boundaries and initiative constraints.

Do not cherry-pick only the friendly or convenient fields.

### 2. Plan within that context

Pass the complete interaction context to `plan_response_tool`. Its
`primary_move` may select direct speech, silence, private reflection, quiet
preparation, or a bounded autonomous action. The plan also supplies tone,
memory-use, voice, required content, forbidden content, and follow-up details.

Quiet hours and `do_not_interrupt` limit what the agent starts. When the
person is speaking (`user_text` is set) the plan always answers; at night the
answer stays in text.

### 3. Act once

Produce the selected response or proposal. Call tools directly; nothing has to
be declared first. Speech, posts, notifications, camera, and microphone calls
pass through `boundary-hook`, which checks the actual input against the policy
and recorded boundaries. A social plan does not bypass that check.

### 4. Record what happened

Call `record_agent_experience` immediately after the response or significant
action. Record the actual event, not the intended or polished version of it.
Useful payload fields include:

```json
{
  "kind": "agent_response",
  "summary": "Answered the setup question and asked for one diagnostic result.",
  "person_id": "kouta",
  "felt_state": {"attentive": 0.8, "uncertain": 0.5},
  "desires_before": {"help": 0.7},
  "desires_after": {"help": 0.3},
  "related_event_ids": [],
  "related_memory_ids": []
}
```

The exact schema is validated by `RecordAgentExperienceInput`. `kind` is an
`ExperienceKind` literal, so the value has to be one of the names the type
lists -- `agent_response`, not `response`. `felt_state` is a mapping, not a
sentence. There is no `channel` field; the model is configured with
`extra="ignore"`, so an unknown key is dropped without an error and the
information it carried is simply lost.

These records are stored in `agent_experiences`. The next
`compose_interaction_context_tool` reads recent rows so past actions constrain
the next plan.

### 5. Record a changed interpretation when there was one

Call `record_interpretation_shift` only when evidence changed how the agent
understands a rule, relationship, convention, or self-model:

```json
{
  "topic": "windows-support",
  "before": "Windows is a best-effort setup target.",
  "after": "Windows Core is a release-gated supported platform.",
  "reason": "The release scope now requires native setup, hooks, doctor, and CI.",
  "person_id": "kouta",
  "related_experience_id": "exp_..."
}
```

Interpretation shifts are stored in `interpretation_shifts`. Their count and
recent content feed later composition and add a do-not-regress constraint to
future plans. Routine restatements are not shifts.

## Reading the Person

People rarely spell out what they feel or want. `observe_person` updates a model
of it from whatever there is: tone, brevity, what they skip, how they took the
last reply, and what they say.

```json
{
  "person_id": "kouta",
  "observation": "Answered in one word and changed the subject.",
  "source": "observed",
  "updates": [
    {"kind": "want", "statement": "Wants to drop the topic.", "strength": "strong"},
    {"reading_id": "reading_...", "direction": "contradicts", "strength": "weak"}
  ]
}
```

The agent does the perceiving; the server keeps the sums:

- Every observation moves a reading's confidence by its strength. Unspoken cues
  add up on their own; nothing waits for the person to confirm it.
- What they say counts for more, and a plain correction replaces what was
  inferred. A polite "I'm fine" is `weak` and only softens it.
- Readings fade towards "don't know": half their weight goes in 6 hours for a
  feeling, 4 days for a want, 30 days for a belief, 60 for knowledge, and 120
  for a preference.
- When the person speaks to something that had been read from cues, it counts as
  right or wrong. The more often one kind of reading was wrong for this person,
  the less the next cue of that kind counts.
- Confidence stays between 0.05 and 0.95, so any reading can be turned around.

`compose_interaction_context_tool` returns the eight surest in `person_readings`,
and the plan asks for the likely ones to shape the reply and for each new message
to update the model. The strengths, half-lives, and thresholds are starting
values chosen by hand, not fitted to conversations.

Readings are omitted on the `x` channel and when `include_private` is false.
`list_person_readings` shows the person how they are read,
`forget_person_reading` deletes a reading, and a boundary with
`deny_actions=["model_mind"]` stops the modelling.

## Why Daybook Fields Can Be Empty

`append_daybook` summarizes social events, but its `concrete_events`,
`noticed_changes`, `relationship_moments`, and related fields are derived from
`agent_experiences` and `interpretation_shifts`. Empty output with no recorded
experience is expected; it does not mean the narrative store is broken.

The correct fix is to close the interaction loop with the record calls, not to
fabricate daybook entries afterward.

## Failure Recovery

- Composition failed: do not plan from an invented context; retry or use
  compatibility behavior explicitly.
- Plan rejected speech: preserve the selected silence/private move.
- Response succeeded but recording failed: retry the same experience with the
  same related event IDs. Do not repeat the outward response.
- Interpretation recording failed: retry the record; do not silently weaken the
  next plan.

## Tool Reference

### Interaction orchestration

- `compose_interaction_context_tool`
- `plan_response_tool`
- `record_agent_experience`
- `record_interpretation_shift`
- `append_private_reflection`
- `compose_private_letter`
- `get_agent_state`

### Social state

- `ingest_social_event`
- `get_social_state`
- `should_interrupt`
- `get_turn_taking_state`
- `summarize_social_context`

### Relationships and commitments

- `upsert_person`
- `ingest_interaction`
- `get_person_model`
- `create_commitment`
- `complete_commitment`
- `list_open_loops`
- `suggest_followup`
- `record_boundary`
- `lift_boundary`
- `observe_person`
- `list_person_readings`
- `forget_person_reading`

### Joint attention

- `ingest_scene_parse`
- `resolve_reference`
- `get_current_joint_focus`
- `set_joint_focus`
- `compare_recent_scenes`

### Boundaries

- `evaluate_action`
- `review_social_post`
- `record_consent`
- `get_quiet_mode_state`

### Self narrative

- `append_daybook`
- `get_self_summary`
- `list_active_arcs`
- `reflect_on_change`

See [`CLAUDE.md`](../CLAUDE.md) for the repository runtime protocol and
[`sociality-mcp/packages/interaction-orchestrator-mcp/`](../sociality-mcp/packages/interaction-orchestrator-mcp/)
for the lower-level package contract.
