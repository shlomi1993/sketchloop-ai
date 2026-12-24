# ADR 0043: Keep Codex concepts through drawing and review them at a pause

Status: accepted

## Context

The owner's live Codex trial for S01, R07, and R09 found that suggestions appeared late and disappeared while the
physical sketch developed. The owner explicitly wants the current concept to remain available while drawing and
the guide to consider a replacement after a pause. This supersedes immediate disappearance caused only by changes
to physical strokes in [ADR 0036](0036-experimental-cli-guides.md).

The trial's quick outline took 16.02 seconds and its pencil refinement another 52.31 seconds. Those are provider
response times, not a local latency target. A saved-paper replay found a brief mismatch when a hand covered some
original strokes. Synthetic checks also found that the previous aspect-ratio filter discarded thin interior
pencil lines and that rendering could hide a moved concept before trying a valid placement on the current frame.
These mechanisms are confirmed. They do not establish an exact replay of every disappearance the owner saw.

## Decision

- Use `codex-completion-v6`. While the person draws, leave the current concept in place and hold all model-proposed
  removals and replacements, including a `followed` removal. Explicit dismissal and Reset keep their existing meaning.
- Detect local stroke activity in the paper view. Allow two pixels of edge jitter and count at least 24 changed
  stroke pixels as activity. Align consecutive views first when the drawing moved, so a camera shift alone does not
  become drawing activity. After two quiet seconds, queue one review of the latest sketch without clearing the concept.
- Hold actions from a response whose source view predates newly observed drawing, even if the person has paused
  before the response arrives. The next turn must judge the latest view. While local activity continues, use the
  lightweight observe phase rather than starting another image generation.
- Select pending refinement from the stored quick concept rather than its currently rendered pixels. A temporarily
  hidden placement must not silently turn a pending refinement into repeated observation turns.
- Keep explicit Suggest, Guidance, and Reset requests pending until a fresh quick concept is accepted. Wait for the
  drawing pause before starting that request, repeat its instruction after an empty or refused response, and let a
  requested replacement supersede the automatic ten-second age guard. Repeated Suggest presses share one pending
  request and do not cancel its running quick response. Each turn records `requested` when serving this request.
- Keep thin interior pencil lines in tracking. Exclude elongated page-edge components only when they touch the canvas
  boundary. Current tracking views keep small existing parts even when new drawing makes another component larger.
- Try a verified placement on the exact rendered frame before hiding. A new pose still requires p90 source-ink distance
  of at most 2.5 pixels, with the existing scale, rotation, distortion, and on-page bounds. A previously verified pose
  may remain when at least 60% of its source ink still agrees within 2.5 pixels. This retains a concept through partial
  line loss without accepting an unverified new pose. Blank or insufficiently visible drawing still hides the overlay.
- Record `codex-tracking-v2`, `drawing_pause_seconds`, and `retained_tracking_percentile` in `guide.json`. Visibility
  transitions retain p90 distance and additionally record `retained_distance_pixels` when the previous pose was tested.
  Older logs remain valid. The drawing schema and inferred-acceptance records do not change.

Alternatives considered: a blanket increase in the pixel-distance threshold would permit visibly misplaced concepts.
A fixed visibility delay would continue displaying an unsupported pose after the drawing left the view. Relying only
on the remote drawing judgment would allow an old response to remove a concept after the person resumed drawing.

## Consequences

The existing concept remains the guide while a pause review or a slow image generation runs. The image service itself
is not faster. A retained pose can outlive part of its original ink, so the new rule is an explicit experimental
tradeoff, not proof of exact alignment or design quality. Local pause thresholds remain provisional for the owner's
trial and are recorded for interpretation.

Offline regressions cover thin pencil strokes, page-edge exclusion, first-frame reacquisition, partial anchor loss,
true loss of the drawing, refinement after a hidden preview, actions held while drawing, obsolete responses after a
pause, and a fresh pause decision. Live confirmation remains the owner's next action. The independent
[guide review](../reviews/codex-online-guide-review-2026-12-24.md) records other issues outside this bounded change.
