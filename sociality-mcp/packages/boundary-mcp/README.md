# boundary-mcp

Action gating for quiet hours, privacy, per-person boundaries, nudge saturation, and social post
review.

Tools:

- `evaluate_action`
- `review_social_post`
- `record_consent`
- `get_quiet_mode_state`

`boundary-hook` runs the same evaluation from Claude Code hooks, on the call that is
about to happen. It denies or stays silent, and never approves. When only a free-text
boundary exists, its wording is attached to the result.

Policy file:

- `socialPolicy.toml`
- override with `SOCIAL_POLICY_PATH`

How `evaluate_action` reads the policy:

- `[[privacy_zones]]` match when `context.zone` (or `context.zone_name`) equals the zone `name`,
  when `context.camera_preset` is in its `camera_presets`, or when `context.camera` is in its
  `cameras`. Use `cameras` for a camera that is bolted in place: it never moves to a preset, so
  no preset list can describe what it sees. An action in the zone's
  `deny_actions` is denied. High urgency still lets in-room actions such as `speak_loud`
  through with `allow_with_override`; publishing actions (`post_image`, `post_text`,
  `post_tweet`, ...) stay denied, because an emergency does not create consent to publish.
  A call that passes none of the three keys matches no zone.
- `[[posting_rules]]` with `require_review_if_person_present = true` denies a post while a
  person is present (`context.scene_contains_face`, `context.person_present`, or
  `payload_preview.person_mentions`) until the caller has run `review_social_post` and
  passes `context.reviewed = true`. `require_face_consent` keeps its previous meaning.
- `[[person_rules]]` `preferred_nudge_style` is returned as `nudge_style` on every result
  for that person so the caller can shape the nudge or reply.
- `person_id` is the caller's claim, not a sensor reading, so it is often missing. A
  `[[person_rules]]` entry with `person_id = "*"` applies to anyone who has no rule of their
  own, including a call with no `person_id`. A named rule wins over `"*"`; it does not merge
  with it. With no `"*"` entry, an unknown person gets no person rule, as before.
- `context.familiarity = "first_time"` counts as a person being present for
  `require_review_if_person_present`. It only tightens: no other value, `"familiar"` included,
  relaxes any rule.

Example MCP config:

```json
{
  "mcpServers": {
    "boundary": {
      "command": "uv",
      "args": ["run", "boundary-mcp"],
      "cwd": "/path/to/embodied-claude/boundary-mcp"
    }
  }
}
```
