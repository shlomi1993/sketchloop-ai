# ADR 0044: Guide one sketch part and keep it available while it is copied

Status: accepted

## Context

For T09, S01, R03, R07, R08, and R09, the owner wants Codex to guide individual parts of a physical sketch rather than complete the entire design. Suggest should offer an alternative, and clicking or circling should choose the part. The current guide must remain available during copying.

The previous prompt explicitly requested a complete concept. The page disabled guide lassos, the application refused them, and clicks did nothing. Removal-only model replies could clear an aged guide. Hand detection used shading-flattened pixels, which can whiten a hand's interior and eliminate the occluder mask. A synthetic covered-anchor check reproduced this loss of evidence.

This decision extends [ADR 0043](0043-keep-codex-concepts-through-drawing.md). It changes the size of the proposed work and the replacement policy, while retaining its quiet-pause, stale-reply, and verified-placement rules.

## Decision

- Use `codex-parts-v8`. Quick turns suggest one local part in approximately two to eight SVG paths. Native refinement develops that same part with the existing reference-image and artifact-provenance rules. The rest of the design remains the person's work.
- `Guide.supports_focus` defaults to false. Codex enables it and implements `request_focus(points)`. One point requests a neighborhood with a radius of 15% of the shorter canvas side, at least 24 pixels. A polygon reuses the existing lasso validation. Other guides keep their existing interactions.
- `GuideSuggestions` routes circles and clicks to focus requests. A queued guide request returns no pool `RevealView`. `CandidateStatusView.guided_focus` enables the existing gesture layer, avoiding a second browser gesture implementation. Existing drawing signatures still reject stale-tab actions.
- Suggest requests another version of the current part. A failed request retains its selected area for retry, including verified paper movement before the request starts. A new focus supersedes older work, including quick turns and process construction. Dismissal cancels an outstanding replacement request. Repeated Suggest presses still coalesce.
- A model may supply a part's `region` as inclusive paper bounds. A human-selected polygon takes precedence. The shown suggestion retains its source-frame polygon, which moves with the same affine map as its strokes. Display clips both vector and native-image suggestions to that polygon.
- Keep the current part until a drawable replacement is accepted at a genuine pause, or the person dismisses or resets it. Removal-only replies cannot clear it. Empty, malformed, out-of-area, drawing-held, and obsolete replies preserve it. The existing automatic minimum display time applies, while explicit alternatives and refinement may replace a young preview.
- Detect hands on the original grayscale frame. Cap exceptional bright pixels at the frame's 80th percentile before detection so filled white borders do not make darker paper look like a hand. Fill enclosed hand interiors before extracting ink. Normalized pixels remain the source of pencil darkness.
- A new pose keeps the existing full source-ink verification. For an already verified pose, exclude occluded source pixels when checking retained ink, requiring at least 30 visible anchor pixels. If a partial occluder covers at least half the anchors and at least 30 pixels, unchanged rectification geometry may retain the previous pose. Occlusion must cover less than 75% of the canvas. Missing geometry, a changed sheet, and blank paper cannot authorize this fallback.
- Covered anchors do not establish a drawing pause. Keep model actions held while that uncertainty remains, and mask guide pixels under the hand and over physical ink. Keep expensive frame preparation outside the control lock, but pair each frame with its overlay atomically.

`guide.json` retains optional suggestion `region` and turn `focus_region` polygons. `codex-tracking-v3` records `retained_by_geometry` when retention evidence changes, separately from measured ink distances. Older records lack these optional fields. No drawing schema migration or inferred-acceptance event is introduced. No dependency is added.

## Consequences

The interface offers local alternatives without replacing the physical sketch. A point chooses an approximate neighborhood, while a circle offers more precise clipping. Bounds enforce where guidance appears, but a prompt cannot prove that the model chose a useful semantic part.

Retention relies on the existing paper stabilizer and provisional thresholds. It preserves visible guide strokes beside a covering hand without permitting an unsupported new pose. A moved or lost sheet can still hide guidance until placement is verified again. A resting hand over most anchors can delay a new suggestion until the view clears.

The replacement guard is shorter because the shared loop owns the display-age checks and actual single-part capacity. The shared loop rejects superseded work before transport and rejects stale background tracking results. Native-image latency is unchanged, and there is no exact-replay claim.

Offline checks cover real overlay pixels, focus clipping and motion, request retry, covered anchors, blank and changed sheets, cancellation during quick and refine work, and a request arriving during process construction. The [flow review](../reviews/codex-guide-flow-review-2026-12-24.md) records the review scope and verification. A live trial must still establish model part quality and sensitivity with the owner's actual camera.
