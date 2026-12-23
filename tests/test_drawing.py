"""
Tests of guided drawings: captures, Prompt versions, reveals with their overlay, failures, finishing, and legacy records.
"""

import cv2
import json
import numpy as np
import pytest
import time

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

from sketchloop.candidates import encode_png
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.candidates.pool import PooledCandidate
from sketchloop.candidates.reveal import trace_candidate
from sketchloop.capture import CapturedSketch, encode_frame
from sketchloop.domain import InvalidRecordError, SketchLoopError, SketchSource, Unavailable
from sketchloop.drawing import GuidedDrawing
from sketchloop.experiments import (FINAL_PROMPT_NOT_RECORDED, ORIGIN_NOT_RECORDED, CaptureTrigger, DrawingEnd, DrawingRecord,
                                    DrawingStudy, LassoStatus, MemoryStore, PromptOrigin, PromptOriginKind,
                                    PromptSuggestionRecord, RevealRecord, RevealRequest, StoreError, StudyCondition, WindowEnd,
                                    decide_suggestion, drawing_from_dict, drawing_to_dict)
from sketchloop.follow import NO_TARGET_REASON, PROVISIONAL_RULE, FollowResult, FollowRule
from sketchloop.preprocessing import decode_grayscale, make_paper_canvas
from tests.conftest import FAKE_FIT_PARAMS, draw_wheel, make_layout_candidate


SESSION_ID: Final = "session"
CANVAS_SIZE: Final = (512, 360)
PartDrawer = Callable[[np.ndarray, bytes], np.ndarray]  # Draws a part's mask on a sheet frame
SUGGESTED_PROMPT: Final = "the sketched object, product design render, studio lighting, white background"
PromptMaker = Callable[..., PromptSuggestionRecord]  # Builds a shown prompt suggestion from its text and ID
LegacyWriter = Callable[..., dict[str, Any]]  # Writes the legacy drawing with stroke suggestions into a session folder
PoolMaker = Callable[[CapturedSketch, Sequence[int]], list[PooledCandidate]]  # Pools one fake candidate per seed
LOWER_LASSO: Final = ((170, 225), (330, 225), (330, 340), (170, 340))  # Below the sheet's rectangle, where the fake adds a ring
RIGHT_LASSO: Final = ((330, 120), (460, 120), (460, 210), (330, 210))  # Right of the rectangle, where the fake adds a line
EMPTY_LASSO: Final = ((10, 10), (120, 10), (120, 80), (10, 80))  # A corner where no fake candidate draws anything


class FlakyDrawingStore(MemoryStore):
    """
    Test-only memory store whose next drawing saves fail, before keeping anything, as a full disk would.
    """

    def __init__(self) -> None:
        """
        Start with no failing drawing saves.
        """
        super().__init__()
        self.failures_left = 0

    def save_drawing(self, session_id: str, record: DrawingRecord, files: Mapping[str, bytes]) -> None:
        """
        Fail while failures are left, then keep the files and record.
        """
        if self.failures_left:
            self.failures_left -= 1
            raise StoreError("Cannot save session/drawing-1/drawing.json: No space left on device. Free disk space, then retry.")

        super().save_drawing(session_id, record, files)


def encode_capture(frame: np.ndarray) -> CapturedSketch:
    """
    Encode a frame as the PNG raw sketch the browser controller would capture, with a fixed 0.01 s capture time.
    """
    image, payload = encode_frame(frame)
    return CapturedSketch(image=image, payload=payload, capture_seconds=0.01)


def start_study_drawing(store: MemoryStore, condition: StudyCondition) -> GuidedDrawing:
    """
    Start a study drawing with fake candidates in the AI condition and none without AI.
    """
    generator = FakeCandidateGenerator() if condition == StudyCondition.AI else None
    return GuidedDrawing(store, SESSION_ID, 1, generator, canvas_width=CANVAS_SIZE[0], canvas_height=CANVAS_SIZE[1],
                         save_interval_seconds=2.0, study=DrawingStudy(condition=condition), reveal_params=FAKE_FIT_PARAMS)


@pytest.mark.sanity
def test_drawing_survives_failed_saves(sheet_capture: CapturedSketch, make_prompt_suggestion: PromptMaker) -> None:
    """
    Failed saves of a capture, a prompt suggestion, and the finish raise, lose nothing, and can be retried.
    """
    store = FlakyDrawingStore()
    drawing = start_study_drawing(store, StudyCondition.AI)

    # A failed interval capture save keeps the capture, and the next save writes its files.
    store.failures_left = 1
    with pytest.raises(StoreError, match="No space left"):
        drawing.record_capture(sheet_capture, source=SketchSource.UPLOAD, rotation=0)
    drawing.record_capture(sheet_capture, source=SketchSource.UPLOAD, rotation=0)
    files = {path for (_, _, path) in store.drawing_files}
    assert len(store.drawings[(SESSION_ID, 1)].captures) == 2, "Both interval captures must be saved"
    assert "captures/capture-0001-raw.jpg" in files, f"The first capture's frame must be saved on the retry, got {files}"

    # A failed prompt suggestion save leaves no entry the page never showed, in memory or in the store.
    store.failures_left = 1
    with pytest.raises(StoreError, match="No space left"):
        drawing.record_prompt_suggestion(make_prompt_suggestion(SUGGESTED_PROMPT))
    assert drawing.record.prompt_suggestions == (), f"The entry must be removed, got {drawing.record.prompt_suggestions}"
    assert store.drawings[(SESSION_ID, 1)].prompt_suggestions == (), "The store must not hold the unsaved entry"

    # A failed finish leaves the drawing open without its final capture, so finishing again ends it with one.
    store.failures_left = 1
    with pytest.raises(StoreError, match="No space left"):
        drawing.finish(sheet_capture, source=SketchSource.UPLOAD)
    assert drawing.is_open and len(drawing.record.captures) == 2, "A failed finish must leave the drawing open as it was"
    record = drawing.finish(sheet_capture, source=SketchSource.UPLOAD)
    finish_captures = [capture.number for capture in record.captures if capture.trigger == CaptureTrigger.FINISH]
    assert record.end == DrawingEnd.FINISHED and store.drawings[(SESSION_ID, 1)] == record, f"Unexpected end {record.end}"
    assert finish_captures == [3] and record.final_capture == 3, f"Expected one finish capture, got {finish_captures}"

    # Every capture's wall-clock time follows the monotonic clock from the start, so a clock step cannot reorder them.
    drifted = [capture.number for capture in record.captures
               if capture.at != record.started_at + timedelta(seconds=capture.seconds_since_start)]
    assert not drifted, f"Captures {drifted} have times off the monotonic clock"


@pytest.mark.sanity
def test_drawing_saved_by_older_versions_loads(tmp_path: Path, write_legacy_drawing: LegacyWriter) -> None:
    """
    A legacy drawing recomputes its decisions, one without newer keys loads them as unrecorded, and one without alignment loads.
    """
    data = write_legacy_drawing(tmp_path)
    unaligned = json.loads(json.dumps(data))
    legacy = drawing_from_dict(json.loads(json.dumps(data)))
    legacy_suggestion = legacy.suggestions[0]

    # The legacy drawing keeps both prompts without Prompt versions, and its stored scores recompute the recorded decision.
    prompts = (legacy.initial_prompt, legacy.guidance_prompt, legacy.prompt_versions)
    assert prompts == ("a car", "add wheels", None), f"The legacy prompts must load unchanged, got {prompts}"
    assert legacy.rule is not None, "The legacy drawing must keep its rule"
    recomputed = decide_suggestion(legacy, legacy_suggestion, legacy.rule)
    assert recomputed == legacy_suggestion.decision, f"The recorded decision must recompute, got {recomputed}"
    stricter = decide_suggestion(legacy, legacy_suggestion, FollowRule(min_new_stroke_pixels=100_000))
    assert stricter.result == FollowResult.UNDETERMINED, f"A stricter rule must change the result, got {stricter}"

    # Delete what T09 slices and T10 added, standing in for a drawing saved before them.
    for key in ("rule", "interval_jpeg_quality", "study", "prompt_suggestions", "final_prompt", "final_prompt_origin",
                "initial_prompt", "guidance_prompt"):
        del data[key]
    for capture in data["captures"]:
        del capture["filled"]
    del data["captures"][1]["follow"]["alignment"]["filled_share"], data["captures"][1]["follow"]["alignment"]["aligned_on"]
    del data["suggestions"][0]["window"], data["suggestions"][0]["decision"], data["suggestions"][0]["prompt_origin"]
    loaded = drawing_from_dict(data)
    suggestion, alignment = loaded.suggestions[0], loaded.captures[1].follow.alignment
    assert loaded.initial_prompt is None and loaded.guidance_prompt == "", "Old drawings must have no invented prompts"

    # The older drawing has no rule, window, decision, masks, or study fields, and its scores can still be decided.
    assert loaded.rule is None and suggestion.window is None and suggestion.decision is None, f"Unexpected {suggestion}"
    assert decide_suggestion(loaded, suggestion, PROVISIONAL_RULE).parts, "An older drawing can still be decided from its scores"
    assert all(capture.filled is None for capture in loaded.captures), "Older captures have no filled mask"
    unrecorded = (loaded.interval_jpeg_quality, alignment.filled_share, alignment.aligned_on)
    assert all(isinstance(value, Unavailable) for value in unrecorded), f"Expected unrecorded values, got {unrecorded}"
    assert loaded.study is None and loaded.prompt_suggestions is None, f"Expected no study fields, got {loaded}"
    assert loaded.final_prompt == Unavailable(FINAL_PROMPT_NOT_RECORDED), f"Unexpected final prompt {loaded.final_prompt}"
    origins = (loaded.final_prompt_origin, suggestion.prompt_origin)
    assert origins == (Unavailable(ORIGIN_NOT_RECORDED),) * 2, f"Expected origins not recorded, got {origins}"

    # A drawing saved before follow detection loads with no follow method and no capture alignment.
    del unaligned["follow_detector"], unaligned["rule"]
    for capture in unaligned["captures"]:
        del capture["follow"]
    for suggestion_data in unaligned["suggestions"]:
        del suggestion_data["window"], suggestion_data["decision"]
    older = drawing_from_dict(unaligned)
    assert older.follow_detector is None and older.captures[1].follow is None, f"Unexpected older drawing {older}"


def break_window_record(data: dict[str, Any], case: str) -> None:
    """
    Change the legacy drawing, whose first suggestion's window the finish ended, so its window contradicts itself.
    """
    first = data["suggestions"][0]
    if case == "decision-without-window":
        first["window"] = None
    elif case == "early-last-capture":
        first["window"]["last_capture"] = 2
    elif case == "deciding-outside":
        first["decision"]["parts"][0] |= {"deciding_capture": 1, "result": "not_followed", "reason": None}
        first["decision"]["result"] = "not_followed"


@pytest.mark.sanity
@pytest.mark.parametrize(("case", "message"), [
    ("decision-without-window", "decision exactly when its window ended"),
    ("early-last-capture", "scored captures"),
    ("deciding-outside", "decided by captures"),
])
def test_drawing_with_contradicting_windows_is_refused(tmp_path: Path, write_legacy_drawing: LegacyWriter, case: str,
                                                       message: str) -> None:
    """
    A drawing.json whose windows end in the wrong place or decide from outside them is refused on load.
    """
    data = write_legacy_drawing(tmp_path)
    break_window_record(data, case)

    # The record names the contradiction.
    with pytest.raises(InvalidRecordError, match=message):
        drawing_from_dict(data)


@pytest.mark.sanity
def test_no_ai_drawing_refuses_all_ai_help(sheet_capture: CapturedSketch, make_prompt_suggestion: PromptMaker) -> None:
    """
    A drawing without AI records its condition with suggestions off and refuses both kinds of suggestion.
    """
    store = MemoryStore()
    drawing = start_study_drawing(store, StudyCondition.NO_AI)
    saved = store.drawings[(SESSION_ID, 1)]

    # The saved record has the condition, suggestions off, no suggester, and an empty prompt suggestion list.
    assert saved.study == DrawingStudy(condition=StudyCondition.NO_AI), f"Expected the no-AI condition, got {saved.study}"
    assert not saved.suggestions_enabled and saved.suggester is None, f"Expected no AI help, got {saved}"
    assert saved.prompt_suggestions == () and saved.final_prompt is None, f"Expected an empty open drawing, got {saved}"

    # Both kinds of suggestion are refused, and nothing is recorded.
    with pytest.raises(SketchLoopError, match="Suggestions are off"):
        drawing.take_reveal_capture(sheet_capture, source=SketchSource.UPLOAD, rotation=0)
    with pytest.raises(SketchLoopError, match="Suggestions are off in this drawing."):
        drawing.record_prompt_suggestion(make_prompt_suggestion(SUGGESTED_PROMPT))
    assert store.drawings[(SESSION_ID, 1)].prompt_suggestions == (), "A refused prompt suggestion must not be recorded"
    assert store.drawings[(SESSION_ID, 1)].captures == (), "A refused reveal must take no capture"


@pytest.mark.sanity
@pytest.mark.parametrize(("prompt", "suggestion_id", "end", "expected_prompt", "expected_origin"), [
    ("a sports car, low and wide", "prompt-a", DrawingEnd.FINISHED, "a sports car, low and wide",
     PromptOrigin(kind=PromptOriginKind.EDITED, prompt_suggestion="prompt-a")),
    ("a car", "prompt-a", DrawingEnd.NEW_SESSION, None, None),
], ids=["edited", "new-session"])
def test_drawing_records_final_prompt(make_prompt_suggestion: PromptMaker, prompt: str | None, suggestion_id: str | None,
                                      end: DrawingEnd, expected_prompt: str | None,
                                      expected_origin: PromptOrigin | None) -> None:
    """
    Finishing records the final prompt and its origin, and a new session records none.
    """
    store = MemoryStore()
    drawing = start_study_drawing(store, StudyCondition.AI)
    drawing.record_prompt_suggestion(make_prompt_suggestion(SUGGESTED_PROMPT, "prompt-a"))
    record = drawing.finish(None, end=end, prompt=prompt, prompt_suggestion_id=suggestion_id)

    # The final prompt and its origin are recorded as given at finish, and none when a new session ended the drawing.
    assert record.final_prompt == expected_prompt, f"Expected final prompt {expected_prompt!r}, got {record.final_prompt!r}"
    assert record.final_prompt_origin == expected_origin, f"Expected origin {expected_origin}, got {record.final_prompt_origin}"
    assert drawing_from_dict(json.loads(json.dumps(drawing_to_dict(record)))) == record, "The finished drawing must load back"


def break_study_record(data: dict[str, Any], case: str) -> None:
    """
    Change the legacy AI drawing, whose first suggestion's prompt came from its prompt suggestion, in the named way.
    """
    if case == "condition-disagrees":
        data["study"] = {"condition": "no_ai"}
    elif case == "kind-disagrees":
        data["suggestions"][0]["prompt_origin"]["kind"] = "edited"


@pytest.mark.sanity
@pytest.mark.parametrize(("case", "message"), [
    ("condition-disagrees", "condition no_ai has suggestions off"),
    ("kind-disagrees", "recorded as edited, but its prompt and suggestion give suggested"),
])
def test_drawing_with_inconsistent_study_fields_is_refused(tmp_path: Path, write_legacy_drawing: LegacyWriter, case: str,
                                                           message: str) -> None:
    """
    A drawing.json whose condition, prompt origins, or final prompt contradict each other is refused on load.
    """
    data = write_legacy_drawing(tmp_path)
    break_study_record(data, case)

    # The record names the broken rule.
    with pytest.raises(InvalidRecordError, match=message):
        drawing_from_dict(data)


def start_candidate_drawing(store: MemoryStore) -> GuidedDrawing:
    """
    Start drawing 1 of a test session with hidden fake candidates and the Initial prompt "a car".
    """
    return GuidedDrawing(store, SESSION_ID, 1, FakeCandidateGenerator(), canvas_width=CANVAS_SIZE[0],
                         canvas_height=CANVAS_SIZE[1], save_interval_seconds=2.0, initial_prompt="a car",
                         reveal_params=FAKE_FIT_PARAMS)


def reveal_in(drawing: GuidedDrawing, captured: CapturedSketch, pool: Sequence[PooledCandidate], *,
              points: Sequence[tuple[int, int]] = (), lasso: int | None = None) -> RevealRecord | None:
    """
    Take a reveal capture, then reveal in a new lasso around the points, or another piece in the given lasso.
    """
    capture, canvas = drawing.take_reveal_capture(captured, source=SketchSource.UPLOAD, rotation=0)
    request = RevealRequest.LASSO if lasso is None else RevealRequest.ANOTHER
    number = lasso if lasso is not None else drawing.record_lasso(points, capture.number).number
    return drawing.reveal(number, request=request, baseline_capture=capture.number, canvas=canvas, candidates=pool)


def compose_preview_of(drawing: GuidedDrawing, frame: np.ndarray) -> np.ndarray:
    """
    Compose the drawing's preview over the frame's paper canvas and decode it.
    """
    canvas = make_paper_canvas(cv2.imencode(".png", frame)[1].tobytes(), 0, *CANVAS_SIZE)
    preview = cv2.imdecode(np.frombuffer(drawing.compose_preview(canvas), np.uint8), cv2.IMREAD_COLOR)
    assert preview is not None, "The preview must decode"
    return preview


def test_reveals_are_saved_once_scored_while_open_and_ended(sheet_frame: np.ndarray, sheet_capture: CapturedSketch,
                                                            draw_part_on_sheet: PartDrawer, make_pool: PoolMaker) -> None:
    """
    Reveals save each candidate once, captures score open reveals, hidden ones included, and windows end by replacement or
    finish.
    """
    store = MemoryStore()
    drawing = start_candidate_drawing(store)
    pool = make_pool(sheet_capture, (0, 5))
    below = reveal_in(drawing, sheet_capture, pool, points=LOWER_LASSO)
    mask = store.drawing_files[(SESSION_ID, 1, below.mask.path)]
    with_piece = encode_capture(draw_part_on_sheet(sheet_frame, mask))
    scored = drawing.record_capture(with_piece, source=SketchSource.UPLOAD, rotation=0)
    rows, columns = np.nonzero(decode_grayscale(mask))
    missed = drawing.dismiss(with_piece, source=SketchSource.UPLOAD, rotation=0, x=500, y=5)
    hidden = (drawing.hide_piece_at(500, 5), drawing.hide_piece_at(int(columns[0]), int(rows[0])), drawing.visible_reveal_count)
    dismissed = drawing.dismiss(with_piece, source=SketchSource.UPLOAD, rotation=0, x=int(columns[0]), y=int(rows[0]))
    after_hiding = (drawing.find_piece_at(int(columns[0]), int(rows[0])), dismissed.window, dismissed.hidden_at is not None)
    reveal_in(drawing, with_piece, pool, points=RIGHT_LASSO)
    reveal_in(drawing, sheet_capture, pool, lasso=2)
    nothing = reveal_in(drawing, sheet_capture, pool, points=EMPTY_LASSO)
    pending_preview = compose_preview_of(drawing, sheet_frame)
    record = drawing.finish(None)

    # Each lasso shows the best candidate not yet shown in it, so Another suggestion gives the runner-up, saved only once.
    reveals = [(reveal.lasso, reveal.request, reveal.candidate, reveal.rank) for reveal in record.reveals]
    expected = [(1, RevealRequest.LASSO, 1, 1), (2, RevealRequest.LASSO, 1, 1), (2, RevealRequest.ANOTHER, 2, 2)]
    assert reveals == expected, f"Unexpected reveals {reveals}"
    assert [candidate.seed for candidate in record.candidates] == [5, 0], f"Unexpected candidates {record.candidates}"
    saved = sorted(path for (_, _, path) in store.drawing_files if path.startswith("candidates/"))
    expected_files = [f"candidates/candidate-{number}/{name}" for number in (1, 2) for name in ("input.png", "output.png")]
    assert saved == expected_files, f"Each revealed candidate must be saved once, got {saved}"

    # A capture is scored against the reveals open when it was taken.
    assert [scores.suggestion for scores in scored.reveal_scores] == [1], f"Unexpected scores {scored.reveal_scores}"

    # A miss takes no capture, and a hit takes one dismiss capture.
    triggers = [capture.trigger for capture in record.captures]
    expected_triggers = [CaptureTrigger.REVEAL, CaptureTrigger.INTERVAL, CaptureTrigger.DISMISS] + [CaptureTrigger.REVEAL] * 3
    assert missed is None and dismissed.number == 1 and triggers == expected_triggers, f"Unexpected captures {triggers}"

    # A right click takes its piece off the overlay and records when, while its window stays open for later captures.
    assert hidden == (None, 1, 0), f"Expected the piece hidden ahead and none left on screen, got {hidden}"
    assert after_hiding == (None, None, True), f"A hidden piece must take no clicks and keep its window, got {after_hiding}"

    # The next lasso replaces the hidden lasso piece, Another suggestion replaces its own lasso's piece, and the finish ends
    # the last, each deciding its window from the captures inside it.
    windows = [(reveal.window.end, reveal.window.last_capture) for reveal in record.reveals]
    assert windows == [(WindowEnd.REPLACED, 4), (WindowEnd.REPLACED, 5), (WindowEnd.FINISHED, 6)], f"Bad windows {windows}"
    assert record.reveals[0].decision.result == FollowResult.FOLLOWED, f"The drawn piece was followed, got {record.reveals[0]}"

    # A lasso with nothing usable waits with a gray outline until the finish cancels it.
    statuses = [lasso.status for lasso in record.lassos]
    assert nothing is None and statuses == [LassoStatus.REVEALED] * 2 + [LassoStatus.CANCELLED], f"Bad lassos {statuses}"
    assert pending_preview[10, 60].tolist() != compose_preview_of(drawing, sheet_frame)[10, 60].tolist(), "No lasso outline"

    # The finished record was saved and loads back unchanged.
    assert store.drawings[(SESSION_ID, 1)] == record, "The finish must save the record"
    assert drawing_from_dict(json.loads(json.dumps(drawing_to_dict(record), allow_nan=False))) == record, "Bad round trip"


@pytest.mark.sanity
def test_outlines_show_lines_to_draw_over_and_take_clicks_in_the_whole_lasso(sheet_frame: np.ndarray, make_pool: PoolMaker,
                                                                             sheet_capture: CapturedSketch) -> None:
    """
    With outlines on, a lasso shows the image's new lines in color with the paper between them, saved as the piece to follow.
    """
    store = MemoryStore()
    params = replace(FAKE_FIT_PARAMS, show_outlines=True, min_attached_share=0.0)
    drawing = GuidedDrawing(store, SESSION_ID, 1, FakeCandidateGenerator(), canvas_width=CANVAS_SIZE[0], initial_prompt="a car",
                            canvas_height=CANVAS_SIZE[1], save_interval_seconds=2.0, reveal_params=params)

    # Stand in for an image drawn over the sketch, with a dark wheel below the sketch's rectangle.
    candidate = make_pool(sheet_capture, (0,))[0]
    width, height = CANVAS_SIZE
    picture = decode_grayscale(candidate.result.payloads[candidate.result.model_input.path]).copy()
    cv2.circle(picture, (250, 285), 40, 30, -1)
    output, payload = encode_png(picture, candidate.result.output.path)
    payloads = dict(candidate.result.payloads) | {output.path: payload}
    result = replace(candidate.result, output=output, payloads=payloads, canvas_box=(0, 0, width, height), preserves_layout=True)
    pool = [replace(candidate, result=result, outlines=trace_candidate(result))]
    plain = compose_preview_of(drawing, sheet_frame)
    reveal = reveal_in(drawing, sheet_capture, pool, points=LOWER_LASSO)
    shown = np.any(compose_preview_of(drawing, sheet_frame) != plain, axis=2)
    mask = decode_grayscale(store.drawing_files[(SESSION_ID, 1, reveal.mask.path)]) > 0

    # Only the saved lines are drawn over the sketch view, which cover a small part of the lasso.
    lasso_area = (330 - 170) * (340 - 225)
    assert mask.any() and np.array_equal(shown, mask), "The preview must show exactly the saved lines"
    assert mask.sum() < 0.2 * lasso_area, f"Expected thin lines, got {mask.sum()} of {lasso_area} lasso pixels"
    assert reveal.pixel_count == mask.sum(), f"The record must count the lines, got {reveal.pixel_count}"
    assert (reveal.target, reveal.target_pixels) == (None, None), "Outlines are scored themselves, with no separate target"

    # A click anywhere in the lasso hits the piece, also far from its thin lines, and the record names the outline method.
    assert not mask[275:296, 240:261].any(), "The wheel's middle must stay empty"
    assert drawing.find_piece_at(250, 285) == 1, "A click between the lines must hit the piece"
    assert drawing.record.candidate_method.params["outline_method"] == "traced-outlines", "The outline method must be recorded"

    # A lasso without any of the image's lines waits instead of showing an empty piece.
    assert reveal_in(drawing, sheet_capture, pool, points=EMPTY_LASSO) is None, "An empty lasso must not be revealed"


def draw_line_in_lower_lasso() -> bytes:
    """
    Encode a canvas mask with one vertical line at the lower lasso's left edge, away from the wheel.
    """
    mask = np.zeros(CANVAS_SIZE[::-1], dtype=np.uint8)
    cv2.line(mask, (180, 232), (180, 335), 255, 3)
    return cv2.imencode(".png", mask)[1].tobytes()


@pytest.mark.parametrize("strokes", ["traced", "elsewhere"])
def test_image_pieces_are_scored_against_the_new_lines_they_add(sheet_frame: np.ndarray, sheet_capture: CapturedSketch,
                                                               draw_part_on_sheet: PartDrawer, make_pool: PoolMaker,
                                                               strokes: str) -> None:
    """
    A piece shown as image pixels fills the lasso, but tracing its wheel is followed and a line elsewhere in the lasso is not.
    """
    store = MemoryStore()
    drawing = start_candidate_drawing(store)
    pool = [make_layout_candidate(make_pool(sheet_capture, (0,))[0], draw_wheel)]
    reveal = reveal_in(drawing, sheet_capture, pool, points=LOWER_LASSO)
    target = store.drawing_files[(SESSION_ID, 1, reveal.target.path)]

    # The piece shows the image in the whole visible lasso, while its target is only the wheel's new lines.
    assert reveal.target_pixels and reveal.target_pixels < reveal.pixel_count / 4, f"Bad target {reveal.target_pixels}"
    rows, columns = np.nonzero(decode_grayscale(target))
    distances = np.hypot(columns - 230, rows - 290)
    assert distances.max() <= 40, f"The target must lie on the wheel, got a pixel {distances.max():.0f} px from its center"

    # Drawing over the wheel follows the piece, and a line elsewhere in the same lasso does not.
    drawn = target if strokes == "traced" else draw_line_in_lower_lasso()
    drawing.record_capture(encode_capture(draw_part_on_sheet(sheet_frame, drawn)), source=SketchSource.UPLOAD, rotation=0)
    record = drawing.finish(None)
    expected = FollowResult.FOLLOWED if strokes == "traced" else FollowResult.NOT_FOLLOWED
    assert record.reveals[0].decision.result == expected, f"Expected {expected}, got {record.reveals[0].decision}"

    # The target is saved and listed with the drawing, and a drawing saved before targets loads without one.
    data = json.loads(json.dumps(drawing_to_dict(record), allow_nan=False))
    assert drawing_from_dict(data) == record, "The target must survive a round trip"
    for item in data["reveals"]:
        del item["target"], item["target_pixels"]
    older = drawing_from_dict(data).reveals[0]
    assert (older.target, older.target_pixels) == (None, None), f"An older reveal must load without a target, got {older}"


@pytest.mark.sanity
@pytest.mark.parametrize("picture", ["white", "sketch_only"])
def test_image_pieces_with_no_new_lines_are_undetermined(sheet_frame: np.ndarray, sheet_capture: CapturedSketch,
                                                         draw_part_on_sheet: PartDrawer, make_pool: PoolMaker,
                                                         picture: str) -> None:
    """
    A white image, or one that only repeats the sketch, still shows its piece but leaves nothing to follow.
    """
    store = MemoryStore()
    drawing = start_candidate_drawing(store)
    draw = (lambda sketch: np.full_like(sketch, 255)) if picture == "white" else (lambda sketch: sketch)
    pool = [make_layout_candidate(make_pool(sheet_capture, (0,))[0], draw)]
    reveal = reveal_in(drawing, sheet_capture, pool, points=LOWER_LASSO)
    with_line = encode_capture(draw_part_on_sheet(sheet_frame, draw_line_in_lower_lasso()))
    scored = drawing.record_capture(with_line, source=SketchSource.UPLOAD, rotation=0)
    record = drawing.finish(None)

    # The piece is shown with an empty target, its captures are not scored, and its decision says why.
    assert reveal is not None and reveal.target_pixels == 0, f"Expected a shown piece with no target, got {reveal}"
    assert scored.reveal_scores == (), f"A piece with nothing to follow must not be scored, got {scored.reveal_scores}"
    decision = record.reveals[0].decision
    assert decision.result == FollowResult.UNDETERMINED, f"Expected undetermined, got {decision.result}"
    assert decision.parts[0].reason == NO_TARGET_REASON, f"Expected the no-target reason, got {decision.parts[0].reason}"


def test_nothing_is_revealed_where_the_camera_cannot_see(sheet_frame: np.ndarray, sheet_capture: CapturedSketch,
                                                        make_pool: PoolMaker) -> None:
    """
    An arm or shadow over the lasso hides the sketch's strokes there, so the candidate's copy of them is not revealed as new.
    """
    drawing = start_candidate_drawing(MemoryStore())
    pool = make_pool(sheet_capture, (0,))
    shadowed = sheet_frame.copy()
    shadowed[240:420, 294:355] = 70  # A band like an arm across the rectangle's lower edge and the area below it
    hidden = reveal_in(drawing, encode_capture(shadowed), pool, points=((200, 170), (320, 170), (320, 330), (200, 330)))

    # The lasso shows nothing that only the dark band could hide, while the lower lasso in full view reveals the fake's ring.
    assert hidden is None, f"Nothing may be revealed under an occluder, got {hidden}"
    assert reveal_in(drawing, sheet_capture, pool, points=LOWER_LASSO) is not None, "The visible lasso must reveal the ring"


def test_guidance_edits_coalesce_and_failed_saves_leave_no_trace(sheet_capture: CapturedSketch,
                                                                 monkeypatch: pytest.MonkeyPatch, make_pool: PoolMaker) -> None:
    """
    Guidance edits within the settle time share a version, and a failed Guidance or reveal save leaves nothing behind.
    """
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    store = FlakyDrawingStore()
    drawing = start_candidate_drawing(store)
    numbers = []
    for seconds, text in ((1.0, "red wheels"), (2.0, "red sports wheels"), (4.0, "a spoiler"), (4.0, "a spoiler")):
        now[0] = 100.0 + seconds
        numbers.append(drawing.save_guidance_prompt(text))
    store.failures_left = 1
    with pytest.raises(StoreError, match="No space left"):
        drawing.save_guidance_prompt("a roof rack")

    # The Initial prompt stays, the empty Guidance at Start is version 1, edits 1.5 s apart or less coalesce, an unchanged
    # text keeps its version, and the failed edit is gone.
    versions = [(version.number, version.text, version.first_edit_seconds, version.last_edit_seconds)
                for version in drawing.record.prompt_versions]
    expected = [(1, "", 0.0, 0.0), (2, "red sports wheels", 1.0, 2.0), (3, "a spoiler", 4.0, 4.0)]
    assert numbers == [2, 2, 3, 3] and versions == expected, f"Unexpected versions {numbers} and {versions}"
    prompts = (drawing.record.initial_prompt, drawing.record.guidance_prompt)
    assert prompts == ("a car", "a spoiler"), f"Expected the Initial prompt and the latest guidance, got {prompts}"

    # A reveal whose save fails is in neither the record nor the overlay, and a retry reveals it as number 1.
    capture, canvas = drawing.take_reveal_capture(sheet_capture, source=SketchSource.UPLOAD, rotation=0)
    lasso = drawing.record_lasso(LOWER_LASSO, capture.number)
    pool = make_pool(sheet_capture, (5,))
    store.failures_left = 1
    with pytest.raises(StoreError, match="No space left"):
        drawing.reveal(lasso.number, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas, candidates=pool)
    unrevealed = (drawing.record.reveals, drawing.record.candidates, drawing.visible_reveal_count)
    assert unrevealed == ((), (), 0), f"A failed save must leave no reveal, got {unrevealed}"
    retried = drawing.reveal(lasso.number, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas,
                             candidates=pool)
    assert (retried.number, retried.candidate, drawing.visible_reveal_count) == (1, 1, 1), f"Unexpected retry {retried}"

    # A dismiss whose save fails rolls back the dismiss capture and pending files, so a retry saves cleanly.
    rows, columns = np.nonzero(decode_grayscale(store.drawing_files[(SESSION_ID, 1, retried.mask.path)]))
    captures_before = len(drawing.record.captures)
    store.failures_left = 1
    with pytest.raises(StoreError, match="No space left"):
        drawing.dismiss(sheet_capture, source=SketchSource.UPLOAD, rotation=0, x=int(columns[0]), y=int(rows[0]))
    rolled_back = (len(drawing.record.captures), drawing.record.reveals[0].hidden_at)
    assert rolled_back == (captures_before, None), f"Failed dismiss must roll back, got {rolled_back}"
    dismissed = drawing.dismiss(sheet_capture, source=SketchSource.UPLOAD, rotation=0, x=int(columns[0]), y=int(rows[0]))
    assert dismissed is not None and dismissed.hidden_at is not None, f"Retry must save dismissal, got {dismissed}"
    assert len(drawing.record.captures) == captures_before + 1, "Retry must add exactly one dismiss capture"


def test_system_loops_and_lassos_replace_only_their_own_kind(sheet_capture: CapturedSketch, make_pool: PoolMaker) -> None:
    """
    A system loop replaces only the previous system loop and a lasso only the previous lasso piece, and a changed sketch
    takes every piece off the screen while a waiting lasso keeps waiting.
    """
    drawing = start_candidate_drawing(MemoryStore())
    pool = make_pool(sheet_capture, (0, 5))

    def reveal_proposed(points: Sequence[tuple[int, int]]) -> RevealRecord | None:
        """
        Reveal in a loop the system proposed around the points.
        """
        capture, canvas = drawing.take_reveal_capture(sheet_capture, source=SketchSource.UPLOAD, rotation=0)
        lasso = drawing.record_lasso(points, capture.number, proposed=True).number
        return drawing.reveal(lasso, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas,
                              candidates=pool)

    # A system loop, then a lasso, then another system loop, then a lasso that finds nothing and waits.
    reveal_proposed(LOWER_LASSO)
    reveal_in(drawing, sheet_capture, pool, points=RIGHT_LASSO)
    both_shown = drawing.visible_reveal_count
    reveal_proposed(LOWER_LASSO)
    reveal_in(drawing, sheet_capture, pool, points=EMPTY_LASSO)
    drawing.clear_reveals(WindowEnd.SKETCH_CHANGED)
    record = drawing.record

    # The lasso left the system loop on screen, and the second system loop replaced only the first.
    ends = [reveal.window.end if reveal.window else None for reveal in record.reveals]
    assert both_shown == 2, f"A lasso piece and a system loop must show together, got {both_shown}"
    expected = [WindowEnd.REPLACED, WindowEnd.SKETCH_CHANGED, WindowEnd.SKETCH_CHANGED]
    assert ends == expected, f"Expected each kind replaced by its own, then a changed sketch, got {ends}"

    # A changed sketch leaves the screen empty, records the loops' kinds, and keeps the waiting lasso.
    kinds = [(lasso.proposed, lasso.status) for lasso in record.lassos]
    expected_kinds = [(True, LassoStatus.REVEALED), (False, LassoStatus.REVEALED), (True, LassoStatus.REVEALED),
                      (False, LassoStatus.PENDING)]
    assert drawing.visible_reveal_count == 0 and kinds == expected_kinds, f"Unexpected lassos {kinds}"
