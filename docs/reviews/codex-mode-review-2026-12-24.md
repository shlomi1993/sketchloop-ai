# Codex Mode Code Review and Refactoring Guide

Date: 2026-12-24  
Reviewed state: `ecd082d` plus uncommitted [ADR 0043](../decisions/0043-keep-codex-concepts-through-drawing.md) and warning-popup worktree changes  
Scope: `codex_guide.py` (1,149 lines), `claude_guide.py` (1,381 lines), `guide.py`, `app/suggestions.py`, `app/controller.py`, `cli/serve.py`, `page/ui.py`, `page/status.py`, `page/static/ui.js`, `page/static/ui.css`, `settings/config.py`, `settings/files.py`, `settings/listed.py`, `configs/codex.toml`, and online-guide tests  
Purpose: actionable handoff for Codex to fix bugs, shrink code size, and improve architecture before resuming Codex-mode development

## Executive Summary

Existing offline tests pass (57 of 57 guide, suggestion, and page tests), and both Ruff and Pyright report zero errors on the Codex-mode modules. However, static auditing, targeted in-process probes, a live webcam test on a stationary A4 sheet, and a live server check in headless Chrome exposed **three P1 bugs**, **eight P2 bugs**, and **one P3 leak** that directly undermine the live drawing experience.

The single highest-impact finding came from the live webcam check. On a completely stationary A4 sketch with no hand in frame, **4 of 9 consecutive frames** falsely triggered the new ADR 0043 drawing-activity detector because small pencil components flickered across the binary `area >= 12` cliff. Because active drawing blocks `Suggest`, forces `OBSERVE`, and rejects incoming replies, sensor noise alone can stall Codex mode and trigger a tight back-to-back retry loop.

Alongside the bug fixes, `codex_guide.py` and `claude_guide.py` have grown to **2,530 lines** across two tightly coupled files. Removing duplicated OpenCV pipelines, consolidating overlapping state flags, trimming repetitive prompt prose, and extracting neutral shared modules can cut roughly **350 to 450 lines** while cutting per-frame CPU overhead nearly in half.

---

## 1. Bugs and Edge Cases

Findings are ranked by live user impact. Every reproduced finding includes exact file locations, observed evidence, and a concrete fix.

| ID | Severity | Area | Evidence |
| --- | --- | --- | --- |
| B01 | **P1** | Stationary webcam triggers false drawing activity | Reproduced on live webcam (4 of 9 still frames) |
| B02 | **P1** | Tight zero-delay API retry loop during drawing | Reproduced in process (`is_turn_due` true 10 ms later) |
| B03 | **P1** | Unbounded immediate 50 s `REFINE` retry loop on image refusal | Reproduced in process (no retry cap, immediate trigger) |
| B04 | **P2** | `Suggest` button locked out for 15 s after an empty quick reply | Reproduced in process (second click ignored, `is_turn_due` false) |
| B05 | **P2** | Background tracker `_track()` still drops small existing parts | Reproduced in process (0 px in `_make_reference_map` vs 95 px in `observe`) |
| B06 | **P2** | 2 s drawing pause review never fires without a new frame | Reproduced in process (`_review_after_pause` stuck true) |
| B07 | **P2** | `observe()` runs duplicate OpenCV work and 181 ms tracking under lock | Reproduced on live webcam (31–40 ms) and moved canvas (181 ms) |
| B08 | **P2** | `close()` transport-construction race and missing final `guide.json` flush | Confirmed in current tree (unfixed from earlier review G02 and G03) |
| B09 | **P2** | Misleading lasso layer, `0/3` capacity badge, and `"outside the canvas"` prompt | Reproduced on live server port 7891 in headless Chrome and source review |
| B10 | **P2** | Inactive pool validation rejects guide camera pacing; `list_models()` ignores `guide_command` | Confirmed in current tree (unfixed G05 plus source audit) |
| B11 | **P2** | Image collector mtime quantization race and error-log write discarding valid reply | Source-confirmed in `CodexProcess` |
| B12 | **P3** | `_verified_warps` and `_placement_visible` leak per turn; wrong message when no concept exists | Reproduced in process |

### B01 (P1): Stationary live webcam frames falsely trigger ADR 0043 drawing activity

- **Location:** [`CodexGuide.observe`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L778-L811) and [`find_drawing_ink`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L223-L239).
- **Evidence (live webcam):** Capturing 10 consecutive 1920x1080 frames of a completely stationary A4 sketch with no hand in view triggered drawing activity on **4 of 9 frame transitions** (`ink_px` ranged from 302 to 366). A frame-by-frame breakdown showed why: on frame 6, one faint 17 px component crossed the binary `area >= 12` threshold (`added = 17`), and on frame 7 it fell back below 12 (`removed = 17`) while another 16 px component popped in (`added = 16`), giving `added + removed = 33 >= DRAWING_CHANGE_PIXELS (24)`.
- **Impact:** Every 2 to 3 frames, `_last_activity_at` resets, keeping `_is_drawing_now()` permanently true. That blocks `Suggest`, forces `CodexPhase.OBSERVE` instead of `QUICK` or `REFINE`, and causes `_apply_reply` to discard incoming 16 s quick concepts and 50 s refinements as stale.
- **Fix:**
  1. Do not detect drawing activity by diffing binary connected-component masks that have a hard `area >= 12` cliff. Instead compare continuous darkness maps (`make_darkness_map(normalized)` or `paper - normalized`) with a clear contrast hysteresis margin, or require changed pixels to have a minimum grayscale delta (`>= 20` levels) outside `occluders` and outside the dilated previous strokes.
  2. Track activity against a **settled baseline** (or smooth over 2 consecutive frames) instead of single-frame pair oscillation where `+17` followed by `-17` sums to `33`.
  3. Add a regression test with realistic Gaussian sensor noise (`sigma = 2..3`) on faint pencil lines near the threshold verifying zero false activity triggers over 10 still frames.

### B02 (P1): Rejected replies during drawing trigger a zero-delay API retry loop

- **Locations:** [`CodexGuide._apply_reply`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L971-L976), [`ClaudeGuide._take_turn`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1265-L1267), and [`ClaudeGuide._is_turn_due`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1085-L1087).
- **Evidence (reproduced):** When `_is_drawing_now()` is true and a reply contains `show` or `remove`, `_apply_reply` appends `"The app kept the current concept while drawing changed. Review it after the person pauses."` to `reply.refused`, which becomes `held`. `_take_turn` unconditionally does `self._events.extend(held)`. Because `ClaudeGuide._is_turn_due` returns `True` immediately whenever `self._events` is non-empty, bypassing `min_turn_seconds`, `_is_turn_due` returned `True` **10 ms later while the user was still actively drawing**.
- **Impact:** Fires rapid back-to-back OpenAI turns during active drawing with zero backoff.
- **Fix:**
  1. Separate **user/app wake events** (which should trigger an immediate turn) from **model feedback notes** (`held` / refusals, which should be attached to the next normally scheduled turn without waking the loop early).
  2. Never wake a new turn while `_is_drawing_now()` is true unless a non-drawing pause or explicit cancel-safe policy says to.

### B03 (P1): Image refusals in `REFINE` cause an unbounded immediate 50-second retry loop

- **Locations:** [`CodexGuide._apply_reply`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L1002-L1007) and [`ClaudeGuide._take_turn`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1265-L1270).
- **Evidence (reproduced):** When a `REFINE` image fails `make_image_strokes` (for example blank output or misalignment), `parse_guide_reply` records the error in `reply.refused` and returns a valid `GuideReply`. In `_apply_reply`, `_refinement_pending` stays `True`, `held` receives the refusal text, `_take_turn` resets `_failures = 0` and appends `held` to `self._events`, and `_is_turn_due` returns `True` **10 ms later** in `CodexPhase.REFINE`.
- **Impact:** If the image generator keeps failing alignment on a tricky sketch, Codex mode burns endless consecutive 50-second image generations without ever stopping or backing off.
- **Fix:** Add a bounded refinement retry budget per quick concept, such as `MAX_REFINEMENT_ATTEMPTS = 2`. Once exhausted, set `_refinement_pending = False`, keep the usable quick vector preview on screen, log why refinement stopped, and wait for a new concept, `Suggest`, or `Guidance`.

### B04 (P2): `Suggest` button silently locks out for `idle_seconds` (15 s) after an empty quick reply

- **Locations:** [`CodexGuide._add_event`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L761-L774), [`CodexGuide._is_turn_due`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L813-L818), and [`CodexGuide._apply_reply`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L997-L999).
- **Evidence (reproduced):** After pressing `Suggest` (`_fresh_concept_requested = True`, `_suggest_requested = True`), if the `QUICK` turn returns an empty `show = ()` with no `held` items, both flags remain `True` while `self._events` is now empty. At `t = 6.0 s` (past `min_turn_seconds = 2.0`), `_is_turn_due` returned `False`. Clicking `Suggest` a second time hit `if by_person and event == SUGGEST_EVENT and self._suggest_requested: return`, dropping the click completely (`events = []`, `_is_turn_due = False`).
- **Impact:** The Suggest button becomes completely unresponsive until `idle_seconds` (15 s) expires.
- **Fix:** Only deduplicate `Suggest` while a `QUICK` turn serving that request is **actively running** (`self._turn_requested and self._thinking_since is not None`) or while a `SUGGEST_EVENT` is already queued in `self._events`. Also let `_is_turn_due` retry an unfulfilled `_fresh_concept_requested` once `min_turn_seconds` has passed and drawing has paused, with a small attempt cap so it cannot loop forever.

### B05 (P2): Background tracker `_track()` still drops small existing parts

- **Locations:** [`CodexGuide._make_reference_map`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L912-L916) and [`ClaudeGuide._track`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1354).
- **Evidence (reproduced):** ADR 0043 states that current tracking views keep small existing parts even when new drawing makes another component larger. While `observe()` and `_place()` pass `include_small_parts=True`, the background `_track()` thread calls `self._make_reference_map(gray)`, which calls `find_drawing_ink(flatten_shading(gray))` with the default `include_small_parts=False` (5% largest-component cutoff). On a synthetic canvas with a large 4,500 px body and a 95 px small part, `_make_reference_map` returned **0 px** for the small part while `observe()` and `_place()` kept **95 px**.
- **Fix:** Pass `include_small_parts=True` when building the current frame's tracking map in `_track()` (or unify tracking-map extraction across `observe()`, `_place()`, and `_track()`).

### B06 (P2): The 2-second drawing pause review never fires if no new camera frame arrives

- **Locations:** [`CodexGuide.observe`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L803-L805) and [`CodexGuide._is_turn_due`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L813-L818).
- **Evidence (reproduced):** After drawing activity sets `_review_after_pause = True` at `t = 1.0 s`, advancing the clock to `t = 4.0 s` without another `observe()` call left `_review_after_pause = True`, `_is_drawing_now() = False`, and `_is_turn_due(4.0) = False`.
- **Impact:** In file-upload mode, during a brief webcam hiccup, or in tests that do not continuously feed frames, the post-pause review never runs until `idle_seconds` (15 s).
- **Fix:** Check `self._review_after_pause and not self._is_drawing_now()` inside `_is_turn_due()` and flush the pause-review event inside `_wait_for_turn()` when taking the turn. Since `_wait_for_turn` already wakes every `WAIT_STEP_SECONDS` (0.25 s), the 2-second pause fires reliably even with zero new frames.

### B07 (P2): `observe()` runs duplicate OpenCV passes and 181 ms tracking while holding `self._condition`

- **Locations:** [`CodexGuide.observe`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L778-L811), [`CodexGuide._place`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L931-L937), and [`ClaudeGuide.draw_overlay`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1027-L1034).
- **Evidence (reproduced):**
  - On every preview frame, `observe()` runs `find_drawing_ink` (which calls `medianBlur(31)` and `find_occluders`), calls `find_occluders` a **second time**, and then calls `medianBlur(31)` a **second time** inside `self._condition`.
  - When `draw_overlay(canvas)` calls `observe(canvas)`, it already holds `self._condition` for the entire call. On a still live webcam frame, `observe()` took **31.1 ms median (39.9 ms max)** and `draw_overlay()` took **37.5 ms median**. On a moved 512x360 frame, `observe()` invoked `track_sketch_ink` (31-scale template match plus ECC) **while holding `self._condition`**, taking **181.0 ms** and blocking `dismiss_at()`, `describe()`, `reset()`, and `_wait_for_turn()`.
- **Fix:** Compute flattened pixels, occluders, sharp ink, drawing ink, and paper mask **once** outside the lock before acquiring `self._condition`. For activity motion compensation, snapshot `_activity_ink` under the lock, run `track_sketch_ink` outside the lock, then commit the activity update under the lock.

### B08 (P2): Transport construction race on `close()` and missing final `guide.json` flush

- **Locations:** [`ClaudeGuide._ask`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1128-L1139), [`ClaudeGuide.close`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1366-L1379), and [`GuideSuggestions.wait_until_stopped`](../../src/sketchloop/app/suggestions.py#L154-L158).
- **Impact (still unfixed from [the earlier review](codex-online-guide-review-2026-12-24.md) G02 and G03):**
  1. `CodexProcess.__init__` runs `codex --version` before `_ask` assigns `self._process`. If `close()` runs during construction, `close()` sees `_process is None`, `GuideSuggestions.wait_until_stopped()` unconditionally returns `True`, and the worker can launch a late CLI turn after `close()` returns.
  2. Right-click dismissals, resets, and tracking visibility transitions update `self._log` in memory only. If the drawing finishes while paused or before another turn completes, `close()` never flushes `guide.json`, losing the final interaction records.
- **Fix:**
  1. Check `self._closed` under `self._condition` both before calling `_start_process` and immediately after it returns; if closed, close the newly constructed process instead of calling `ask()`.
  2. Implement `GuideSuggestions.wait_until_stopped(timeout_seconds)` to join `self.guide`'s worker and tracker threads and report actual completion.
  3. Flush `guide.json` atomically once in `close()` after the worker thread ends when `self._folder` is set.

### B09 (P2): Guide-mode UI leaks lasso affordances, misleading `0/3` capacity, and `"outside the canvas"` prompt text

- **Locations:** [`SketchPage.build_study_drawing_outputs`](../../src/sketchloop/page/ui.py#L267), [`syncLassoLayer`](../../src/sketchloop/page/static/ui.js#L163-L195), [`describe_candidate_progress`](../../src/sketchloop/page/status.py#L211-L214), and [`ClaudeGuide._describe_turn`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L1114-L1117).
- **Evidence (live server port 7891 + headless Chrome):** Launching `SketchPage` in Codex mode rendered `#study-sketch-view` with `class="... lasso ..."` and rendered `#another-suggestion` (Suggest) with `data-ready="0/3"`.
  1. **Lasso affordance:** Once a sketch loads, `ui.js` installs the full left-drag lasso canvas and left-click ripple, even though `GuideSuggestions.reveal_in_lasso` rejects lassos and `show_next_at` does nothing.
  2. **Misleading `0/3` / `1/3` badge:** `CodexGuide._apply_reply` always slices `reply.show[:1]` and replaces all other suggestions, so `shown` is always 0 or 1 while `max_suggestions` defaults to 3.
  3. **Misleading `"outside the canvas"` prompt:** When `CodexGuide._place()` temporarily hides a suggestion due to occlusion (`shapes=(), raster=None`), `_describe_turn` calls `describe_place((), None)` which returns `"outside the canvas"`, misleading Codex into thinking the proposal drifted off-screen.
- **Fix:**
  1. Use a separate class (such as `guide-view`) in guide mode so `ui.js` keeps right-click dismissal while disabling left-drag lasso drawing and left-click ripple.
  2. Either set `CodexGuide`'s effective `max_suggestions` to `1` or omit the `x/y` pool fraction on the Suggest button in guide mode (`candidates.guided`).
  3. In `_describe_turn`, report a temporarily hidden suggestion as `"temporarily hidden while tracking"` instead of `"outside the canvas"` (using the stored unhidden suggestion bounds plus a visibility note).

### B10 (P2): Inactive pool validation rejects guide camera settings and `list_models()` ignores `guide_command`

- **Locations:** [`check_candidate_settings`](../../src/sketchloop/settings/config.py#L324) and [`CodexGuide.list_models`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L744-L759).
- **Issues:**
  1. `settings/config.py` still enforces `candidates.settle_seconds >= ui.capture_interval_seconds` even when `debug.guide` is set and the candidate pool is unused, rejecting valid guide configs edited through `sketchloop config`.
  2. `CodexGuide.list_models()` hardcodes `[CODEX_COMMAND, "debug", "models"]` without `env=build_codex_environment(...)` and ignores `debug.guide_command`, so custom Codex executables or isolated `CODEX_HOME` setups cannot list their models accurately. Notice also that `list_models()` took **1.15 s** synchronously on our machine when queried live.
- **Fix:** Skip the `settle_seconds >= capture_interval_seconds` check when `settings.debug.guide is not None` (preserving type validation and image-mode checks). Pass `env=build_codex_environment([command])` in `list_models()` and allow an optional configured command path.

### B11 (P2): `CodexProcess._collect_images` mtime race and error-log write discarding valid replies

- **Locations:** [`CodexProcess._collect_images`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L618-L633) and [`CodexProcess._run_command`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L609-L616).
- **Issues:**
  1. `_collect_images` compares `path.stat().st_mtime_ns < started_ns` where `started_ns = time.time_ns()`. On filesystems with millisecond or coarse mtime quantization, a newly created file's `st_mtime_ns` can truncate slightly below `time.time_ns()`, silently skipping the generated image even though `path.name not in previous` already proves it is new.
  2. In `_run_command`, if writing `stderr` to `self._error_log` raises `OSError`, it raises `GuideError` **after** the CLI already succeeded and returned a valid reply, discarding the completed turn.
  3. `CodexProcess.close()` deletes `self._folder` immediately after `self.kill()` without waiting for an in-flight `_run_command` to finish exiting, which can trigger spurious `FileNotFoundError`s in `_run_command` or `ask()`.
- **Fix:** Rely on `path.name not in previous` (or subtract a 1-second quantization slack from `started_ns`), warn to stderr instead of failing a completed turn if appending `self._error_log` fails, and defer deleting `self._folder` until `_run_command` has released `self._process`.

### B12 (P3): Memory leak in `_verified_warps` / `_placement_visible` and wrong message on empty screen

- **Locations:** [`ClaudeGuide._end_suggestion`](../../src/sketchloop/experiments/online_guides/claude_guide.py#L960-L963) and [`CodexGuide._apply_reply`](../../src/sketchloop/experiments/online_guides/codex_guide.py#L971-L976).
- **Evidence (reproduced):**
  1. When `_end_suggestion` ended turn 1's suggestion, `_reference_maps` and `_warps` were cleared, while `_verified_warps` and `_placement_visible` still held key `1` indefinitely.
  2. When `self._suggestions` is empty (before the first suggestion lands or right after Reset) and a slight stroke change occurs during a 16 s `QUICK` turn, `_apply_reply` discards the first concept and prints `"The app kept the current concept while drawing changed"` even though no concept exists.
- **Fix:** Override `_end_suggestion` in `CodexGuide` to pop unused turns from `_verified_warps` and `_placement_visible`. When `self._suggestions` is empty and the person is not actively drawing right now, allow a fresh quick concept to land (or at minimum phrase the message accurately).

---

## 2. Making the Code Shorter and More Concise

Applying these simplifications removes roughly **350 to 450 lines** across `codex_guide.py` and `claude_guide.py` while improving readability and runtime performance.

### S01: Unify per-frame ink and paper mask extraction (saves ~30 lines and halves live CPU)

Currently the exact same 31x31 median blur and `>= 12` contrast threshold is written three times in `codex_guide.py` (`find_source_ink` line 209, `observe` line 809, `_place` line 935), and `find_occluders` runs twice per frame in `observe()`.

Replace all three with one small helper returning a lightweight tuple or dataclass:

```python
@dataclass(frozen=True, slots=True)
class InkMasks:
    """
    Ink and occluder masks extracted once from a shading-flattened canvas.
    """
    occluders: np.ndarray
    raw_ink: np.ndarray      # (paper - normalized) >= 12
    source_ink: np.ndarray   # raw_ink & ~occluders, components >= 3 px
    paper_ink: np.ndarray    # raw_ink | occluders (masked out of overlays)
```

`observe()`, `_place()`, and `find_drawing_ink()` then reuse one single `medianBlur(31)` and one single `find_occluders()` per frame.

### S02: Deduplicate repeated OpenCV boilerplate into three tiny helpers (saves ~60 lines)

1. **`filter_components(mask, min_area, predicate=None)`:** Replaces three identical `connectedComponentsWithStats` + list-comprehension + `np.isin` blocks in `find_source_ink` (L210), `find_drawing_ink` (L227), and `make_image_strokes` (L482).
2. **`mask_bounds(mask) -> tuple[int, int, int, int] | None`:** Replaces four identical `rows, columns = np.nonzero(...); int(columns.min()), int(rows.min()), int(columns.max() + 1), int(rows.max() + 1)` blocks in `find_sketch_placement` (L261), `choose_completion_box` (L317), `find_completion_translation` (L334), and `CodexProcess.ask` (L656).
3. **`distance_to_mask(mask) -> np.ndarray`:** Replaces five identical `cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)` calls (L218, L253, L264, L333, L478).

### S03: Collapse 9 overlapping `CodexGuide` state fields into 2 small state dataclasses (saves ~45 lines and prevents state-desync bugs)

`CodexGuide.__init__` currently maintains nine loosely coordinated mutable flags:
`_reply_phase`, `_refinement_pending`, `_request_revision`, `_turn_revision`, `_last_activity_at`, `_review_after_pause`, `_fresh_concept_requested`, `_suggest_requested`, `_turn_requested`.

Grouping them into:
- `_ActivityTracker`: owns `_baseline_ink`, `_last_activity_at`, `_review_after_pause`, and `is_drawing(now)` / `record_frame(...)` / `take_pause_review(now)`.
- `_ConceptRequest`: owns `revision`, `pending_fresh`, `suggest_in_flight`, `refinement_attempts_left`, `phase`.

makes `_add_event`, `_is_turn_due`, `_describe_turn`, and `_apply_reply` dramatically easier to read, test, and reason about—and directly eliminates B02, B03, B04, and B06.

### S04: Tighten `CODEX_PROMPT` (saves ~35 lines and ~35% system-prompt tokens)

`CODEX_PROMPT` is currently 81 lines and repeats the same rules across four sections (preserving anchors is stated 5 times, keeping the existing completion while drawing is stated 4 times, avoiding tiny isolated details is stated 4 times, and `{max_suggestions}` contradicts `reply.show[:1]`). Condensing it to ~45 crisp, non-repetitive lines with concrete single-concept rules cuts prompt tokens, reduces instruction drift, and removes the `{max_suggestions}` contradiction.

### S05: Small local cleanups

- Hoist `DRAWING_REACH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DRAWING_REACH_PIXELS + 1,) * 2)` to module level instead of recreating it on every `observe()` call.
- Move Claude-only turn log fields (`api_milliseconds`, `session_cost_usd`) out of shared `ClaudeGuide._take_turn` into `ClaudeGuide._extend_turn_log` so Codex logs are not cluttered with `null` Claude keys.
- In `ClaudeGuide.show_latest_turn`, reuse the already flattened frame or cache it rather than re-running `flatten_shading(gray)` on every debug-panel refresh.

---

## 3. Code Quality and Architectural Improvements

### Q01: Break `class CodexGuide(ClaudeGuide)` into a neutral shared guide package

Right now `claude_guide.py` (1,381 lines) and `codex_guide.py` (1,149 lines) total **2,530 lines**, and `CodexGuide` subclasses `ClaudeGuide` while directly mutating **17+ private attributes** (`_condition`, `_suggestions`, `_events`, `_log`, `_process`, `_newest`, `_newest_version`, `_reference_maps`, `_warps`, `_thinking_since`, `_sketching`, `_width`, `_height`, `_folder`, `_clock`, `_seconds`, `_end_suggestion`). Deleting `claude_guide.py` breaks Codex.

Splitting `src/sketchloop/experiments/online_guides/` into small, single-responsibility modules makes both providers cleaner and independently removable:
- `svg.py` (~220 lines): SVG path/ellipse sampling, `parse_guide_reply`, `draw_guide_overlay`, `find_suggestion_at`, `describe_place`.
- `loop.py` (~380 lines): Neutral `OnlineGuide(Guide)` base loop, `GuideProcess` protocol, `GuideSuggestion`, `GuideReply`, shared scheduling, safe transport construction/close, and atomic final log flush.
- `tracking.py` (~220 lines): `InkMasks`, `find_drawing_ink`, `track_sketch_ink`, `choose_completion_box`, `make_image_strokes`, and `is_plausible_warp`.
- `claude_guide.py` (~180 lines): `ClaudeProcess`, `CLAUDE_PROMPT`, and thin `ClaudeGuide(OnlineGuide)`.
- `codex_guide.py` (~350 lines): `CodexProcess`, `CODEX_PROMPT`, and `CodexGuide(OnlineGuide)`.

### Q02: Enforce a strict locking discipline

Never run OpenCV image processing (`flatten_shading`, `medianBlur`, `find_occluders`, `track_sketch_ink`, `cv2.warpAffine`) inside `self._condition`. Follow the same pattern `_track()` already uses: snapshot minimal inputs under `self._condition`, run CV outside the lock, then commit results under `self._condition` (checking `_newest_version` if needed).

### Q03: Fix missing docstrings and contract mismatches

- Add docstrings to `CodexGuide._is_drawing_now`, `CodexGuide.observe`, and `CodexGuide._is_turn_due` to satisfy repository style rules in `AGENTS.md`.
- Align `CodexGuide`'s single-concept model with `GuideStatus` and `settings/listed.py`: either remove `debug.guide_max_suggestions` from Codex or cap `CodexGuide.describe().max_suggestions` at `1` so the UI never displays a misleading `1/3`.

### Q04: Keep `tests/experiments/online_guides/` fast and behavioral

Add focused, millisecond-fast offline unit tests for B01–B08 using synthetic noisy canvases, injected clocks, and event-gated process factories rather than fixed `time.sleep` delays. Specifically cover:
- 10 still noisy frames producing 0 false drawing-activity triggers (B01).
- Active drawing refusal NOT waking an immediate retry loop (B02).
- `REFINE` image refusals stopping after `MAX_REFINEMENT_ATTEMPTS` and retaining the quick preview (B03).
- Empty `QUICK` response to `Suggest` allowing immediate re-click and bounded retry (B04).
- Background `_track()` preserving small existing parts (B05).
- 2-second pause firing with no subsequent frames (B06).
- `close()` during blocked `_start_process` and flushing final `guide.json` on paused dismissal (B08).
- Guide-mode page outputs omitting the `lasso` class while keeping right-click dismissal (B09).

---

## 4. Recommended Implementation Sequence for Codex

Tackle the work in small, independently verifiable commits:

1. **Fix live-blocking P1 bugs (B01, B02, B03) + B04, B05, B06:** Stabilize drawing-activity detection against webcam sensor noise, decouple model feedback (`held`) from immediate turn wakeups, cap `REFINE` retries, fix `Suggest` re-clicks after empty replies, align `_track()` with `include_small_parts=True`, and trigger `_review_after_pause` inside `_is_turn_due` / `_wait_for_turn`. Add fast offline regressions for all six.
2. **Fix lock contention and lifecycle safety (B07, B08, B11, B12):** Extract `InkMasks` (S01) so `observe()` and `_place()` compute masks once outside `self._condition`, close the `_start_process` shutdown race, flush `guide.json` on `close()`, fix `_collect_images` mtime handling and `_error_log` failure handling, and clean up `_verified_warps` / `_placement_visible` on `_end_suggestion`.
3. **Fix UI and settings polish (B09, B10):** Disable the lasso drag/ripple affordance in guide mode while preserving right-click dismissal, fix the `0/3` Suggest badge and `"outside the canvas"` prompt wording, skip inactive pool settling validation for guide configs, and pass `build_codex_environment` in `list_models()`.
4. **Refactor and simplify (S02–S05, Q01–Q03):** Extract `svg.py`, `loop.py`, and `tracking.py`, deduplicate OpenCV helpers, consolidate Codex state flags into small dataclasses, condense `CODEX_PROMPT`, add missing docstrings, and update `docs/call-graph.html`.
5. **Re-verify live with the webcam:** Repeat the 10-frame still-sheet webcam check (expecting **0/9 false drawing triggers** and `< 15 ms` per `observe()` call) and verify a real drawing -> pause -> suggest -> refine cycle on port 7890.
