"""
Tests of the hidden-candidate drawing records: their JSON round trip, load checks, older drawings, and reveal decisions.
"""

import hashlib
import json
import pytest

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Final

from sketchloop.candidates.pool import DropReason, JobKind
from sketchloop.candidates.reveal import CandidateFit
from sketchloop.domain import (BackendIdentity, ColorMode, EffectiveSettings, ExecutionKind, ImageRef, InvalidRecordError,
                               SketchSource, Unavailable)
from sketchloop.experiments import (CandidateEvent, CandidateEventKind, CandidateRecord, CaptureRecord, CaptureTrigger,
                                    DrawingRecord, LassoRecord, LassoStatus, PromptVersion, RevealRecord, RevealRequest,
                                    SuggestionWindow, WindowEnd, decide_reveal, drawing_from_dict, drawing_to_dict,
                                    list_drawing_images)
from sketchloop.follow import (NO_USABLE_CAPTURE_REASON, PROVISIONAL_RULE, Alignment, CaptureScores, FollowMethod,
                               FollowResult, FollowRule, PartScores, decide_follow)


START: Final = datetime(2026, 12, 3, 10, 0, tzinfo=timezone.utc)
FOLLOW_METHOD: Final = FollowMethod(name="aligned-strokes", version="3", params={"tolerance": 4})
TOLERANCES: Final = (4, 8, 16, 24)


def make_image(path: str, width: int = 512, height: int = 360, mode: ColorMode = ColorMode.L) -> ImageRef:
    """
    Describe an image at the path, with a checksum of the path's bytes.
    """
    return ImageRef(path=path, width=width, height=height, mode=mode, media_type="image/png",
                    sha256=hashlib.sha256(path.encode()).hexdigest())


def make_scores(reveal: int, seconds_since_shown: float, coverage: float) -> CaptureScores:
    """
    Build an aligned capture's scores against one reveal, with the given coverage at every tolerance.
    """
    part = PartScores(part=0, occluded_share=0.0, new_pixels_near=200, coverage={tolerance: coverage for tolerance in TOLERANCES},
                      precision={tolerance: 0.9 for tolerance in TOLERANCES}, chamfer_part_to_new=3.0, chamfer_new_to_part=2.0)
    alignment = Alignment(converged=True, correlation=0.9, warp=((1, 0, 0), (0, 1, 0), (0, 0, 1)), occluded_share=0.0)
    return CaptureScores(suggestion=reveal, seconds_since_shown=seconds_since_shown, alignment=alignment,
                         new_stroke_pixels=300, parts=(part,))


def make_capture(number: int, trigger: CaptureTrigger, seconds: float, *scores: CaptureScores) -> CaptureRecord:
    """
    Build a capture with a canvas taken the given seconds after the start, scored against the given reveals.
    """
    return CaptureRecord(number=number, trigger=trigger, at=START + timedelta(seconds=seconds), seconds_since_start=seconds,
                         source=SketchSource.UPLOAD, frame_age_seconds=Unavailable("upload"), rotation=0,
                         raw=make_image(f"captures/capture-{number:04d}-raw.png"),
                         canvas=make_image(f"captures/capture-{number:04d}.png"), steps=(), timings_seconds={}, failure=None,
                         reveal_scores=scores)


def make_candidate(number: int) -> CandidateRecord:
    """
    Build a revealed fake candidate record numbered as given.
    """
    folder = f"candidates/candidate-{number}"
    controls = {"instruction_template": "continuation-v1", "steps": Unavailable("fake"), "width": 512, "height": 384}
    return CandidateRecord(number=number, id=f"candidate-{number}", job=JobKind.BATCH, prompt_version=2, prompt="a car",
                           seed=7 + number, source_seconds=5.0, after_capture=1, generated_seconds=6.0,
                           generator=BackendIdentity(adapter="fake", adapter_version="1", execution=ExecutionKind.FAKE,
                                                     model_id=Unavailable("fake")),
                           effective=EffectiveSettings(prompt="Add one small part.", negative_prompt=None, controls=controls),
                           canvas_box=(0, 0, 512, 360), model_input=make_image(f"{folder}/input.png", 512, 384),
                           output=make_image(f"{folder}/output.png", 512, 384, ColorMode.RGB),
                           timings_seconds={"generation": 0.1}, peak_memory_bytes=Unavailable("fake"))


def make_reveal(number: int, lasso: int, baseline: int, shown_seconds: float, window: SuggestionWindow | None,
                window_scores: list[tuple[int, CaptureScores]]) -> RevealRecord:
    """
    Build a reveal of candidate `number`, decided from the window scores when its window ended.
    """
    shown_at = START + timedelta(seconds=shown_seconds)
    decision = decide_follow(window_scores, 1, PROVISIONAL_RULE, (FOLLOW_METHOD.name, FOLLOW_METHOD.version)) if window else None
    return RevealRecord(number=number, id=f"reveal-{number}", lasso=lasso, request=RevealRequest.LASSO,
                        requested_at=shown_at - timedelta(seconds=0.5), shown_at=shown_at, baseline_capture=baseline,
                        candidate=number, fit=CandidateFit(scale=0.82, shift_x=31.0, shift_y=-4.0, cost_pixels=3.1),
                        mask=make_image(f"reveals/reveal-{number}/revealed.png"), pixel_count=812, skeleton_pixels=301,
                        attached_share=0.91, score=738.9, rank=1, usable_candidates=2, aligned_candidates=4,
                        pool_candidates=6, color=("#0072B2", "#E69F00")[number - 1], timings_seconds={"alignment": 1.3},
                        window=window, decision=decision)


def build_record() -> DrawingRecord:
    """
    Build an open AI drawing with two lassos, a dismissed reveal, an open reveal, and candidate events.
    """
    coverages = {3: 0.1, 4: 0.2, 5: 0.6, 6: 0.7}
    scores_1 = {number: make_scores(1, 2 * number - 4.5, coverage) for number, coverage in coverages.items()}
    captures = (
        make_capture(1, CaptureTrigger.INTERVAL, 1.0),
        make_capture(2, CaptureTrigger.REVEAL, 10.0),
        make_capture(3, CaptureTrigger.INTERVAL, 12.0, scores_1[3]),
        make_capture(4, CaptureTrigger.REVEAL, 14.0, scores_1[4]),
        make_capture(5, CaptureTrigger.INTERVAL, 16.0, scores_1[5], make_scores(2, 1.5, 0.0)),
        make_capture(6, CaptureTrigger.DISMISS, 18.0, scores_1[6], make_scores(2, 3.5, 0.0)),
        make_capture(7, CaptureTrigger.INTERVAL, 20.0, make_scores(2, 5.5, 0.0)),
    )
    dismissed = SuggestionWindow(ended_at=START + timedelta(seconds=18), end=WindowEnd.DISMISSED, last_capture=6)
    reveals = (make_reveal(1, 1, 2, 10.5, dismissed, sorted(scores_1.items())), make_reveal(2, 2, 4, 14.5, None, []))
    lassos = tuple(LassoRecord(number=number, at=START + timedelta(seconds=seconds), seconds_since_start=seconds, capture=capture,
                               points=((210, 230), (260, 228), (280, 280), (220, 290)), status=LassoStatus.REVEALED)
                   for number, capture, seconds in ((1, 2, 10.0), (2, 4, 14.0)))
    events = (
        CandidateEvent(kind=CandidateEventKind.GENERATED, seconds_since_start=6.0, candidate="candidate-1", job=JobKind.BATCH,
                       prompt_version=2, generation_seconds=0.1),
        CandidateEvent(kind=CandidateEventKind.DROPPED, seconds_since_start=8.0, candidate="other", job=JobKind.TOP_UP,
                       prompt_version=1, reason=DropReason.OLD_PROMPT, cost_pixels=2.5),
        CandidateEvent(kind=CandidateEventKind.FAILED, seconds_since_start=9.0, job=JobKind.TOP_UP, prompt_version=2,
                       message="CandidateTimeoutError: No answer within 120 s."),
        CandidateEvent(kind=CandidateEventKind.WORKER_RESTARTED, seconds_since_start=9.5),
    )
    return DrawingRecord(schema_version=1, number=1, drawing_id="drawing", started_at=START, ended_at=None, end=None,
                         canvas_width=512, canvas_height=360, save_interval_seconds=2.0, suggestions_enabled=True,
                         suggester="FakeCandidateGenerator", captures=captures, suggestions=(), final_capture=None,
                         follow_detector=FOLLOW_METHOD, rule=PROVISIONAL_RULE, final_prompt=None, final_prompt_origin=None,
                         initial_prompt="a car", prompt_versions=(PromptVersion(number=1, text="a car", first_edit_seconds=0.0,
                                                                                last_edit_seconds=0.0),
                                                                  PromptVersion(number=2, text="a car, side view",
                                                                                first_edit_seconds=4.0, last_edit_seconds=5.0)),
                         candidate_method=FollowMethod(name="hidden-candidates", version="1", params={"pool_size": 6}),
                         candidate_generator=make_candidate(1).generator, candidates=(make_candidate(1), make_candidate(2)),
                         lassos=lassos, reveals=reveals, candidate_events=events)


@pytest.mark.sanity
def test_hidden_candidate_drawing_round_trips_and_lists_its_files() -> None:
    """
    A drawing with every new record survives drawing.json unchanged and lists candidate and reveal files for verification.
    """
    record = build_record()
    loaded = drawing_from_dict(json.loads(json.dumps(drawing_to_dict(record), allow_nan=False)))

    # Every record and the scores' reveal numbers come back unchanged.
    assert loaded == record, "drawing.json must reload the hidden-candidate records unchanged"
    saved: dict[str, Any] = drawing_to_dict(record)
    assert saved["captures"][4]["reveal_scores"][1]["reveal"] == 2, "Scores must name their reveal"

    # Candidate inputs and outputs and reveal masks are recorded files.
    paths = {image.path for image in list_drawing_images(record)}
    expected = {"candidates/candidate-1/input.png", "candidates/candidate-2/output.png", "reveals/reveal-2/revealed.png"}
    assert expected <= paths, f"Missing recorded files {sorted(expected - paths)}"


@pytest.mark.sanity
def test_older_drawing_loads_new_keys_as_null() -> None:
    """
    A drawing.json without the hidden-candidate keys loads each of them as null, as drawings saved before T09b do.
    """
    data = drawing_to_dict(replace(build_record(), suggestions_enabled=False, suggester=None, captures=(), prompt_versions=None,
                                   candidate_method=None, candidate_generator=None, candidates=None, lassos=None, reveals=None,
                                   candidate_events=None))
    for key in ("prompt_versions", "candidate_method", "candidate_generator", "candidates", "lassos", "reveals",
                "candidate_events"):
        del data[key]
    newer: dict[str, Any] = drawing_to_dict(build_record())
    first_capture = newer["captures"][0]
    data["captures"] = [{key: value for key, value in first_capture.items() if key != "reveal_scores"}]
    loaded = drawing_from_dict(data)

    # Nothing new is invented for the older drawing.
    values = (loaded.prompt_versions, loaded.candidate_method, loaded.candidate_generator, loaded.candidates, loaded.lassos,
              loaded.reveals, loaded.candidate_events, loaded.captures[0].reveal_scores)
    assert values == (None,) * 8, f"Expected every new value null, got {values}"


def break_numbering(data: dict) -> None:
    """
    Number the second candidate 3.
    """
    data["candidates"][1]["number"] = 3


def break_reveal_lasso(data: dict) -> None:
    """
    Make the second reveal name a lasso that does not exist.
    """
    data["reveals"][1]["lasso"] = 5


def break_reveal_candidate(data: dict) -> None:
    """
    Make the second reveal name a candidate that does not exist.
    """
    data["reveals"][1]["candidate"] = 9


def break_baseline(data: dict) -> None:
    """
    Make the first reveal's baseline an interval capture.
    """
    data["reveals"][0]["baseline_capture"] = 1


def break_lasso_capture(data: dict) -> None:
    """
    Make the first lasso's capture an interval capture.
    """
    data["lassos"][0]["capture"] = 3


def break_mask_size(data: dict) -> None:
    """
    Give the first reveal's mask another size than the canvas.
    """
    data["reveals"][0]["mask"]["width"] = 256


def break_lasso_points(data: dict) -> None:
    """
    Move one lasso point outside the canvas.
    """
    data["lassos"][0]["points"][0] = [512, 10]


def break_score_before_shown(data: dict) -> None:
    """
    Score the second reveal on a capture taken before it was shown.
    """
    data["captures"][2]["reveal_scores"].append(data["captures"][4]["reveal_scores"][1])


def break_score_after_window(data: dict) -> None:
    """
    Score the dismissed reveal on a capture after its window ended.
    """
    data["captures"][6]["reveal_scores"].append(data["captures"][5]["reveal_scores"][0])


def break_decision(data: dict) -> None:
    """
    Remove the dismissed reveal's window while keeping its decision.
    """
    data["reveals"][0]["window"] = None


def break_no_ai(data: dict) -> None:
    """
    Turn the drawing into a no-AI one while keeping its lassos.
    """
    data["suggestions_enabled"], data["suggester"] = False, None


def break_prompt_versions(data: dict) -> None:
    """
    Number the second prompt version 3.
    """
    data["prompt_versions"][1]["number"] = 3


@pytest.mark.sanity
def test_drawing_with_broken_hidden_candidate_records_is_refused(read_refusal: Callable[..., str]) -> None:
    """
    Gaps, missing references, wrong baselines and sizes, scores outside windows, and AI records without AI are refused on load.
    """
    breakers = [
        (break_numbering, "Candidate numbers"),
        (break_reveal_lasso, "names a missing lasso"),
        (break_reveal_candidate, "names a missing candidate"),
        (break_baseline, "baseline must be a reveal capture"),
        (break_lasso_capture, "capture must be a reveal capture"),
        (break_mask_size, "mask"),
        (break_lasso_points, "inside the canvas"),
        (break_score_before_shown, "not open"),
        (break_score_after_window, "not open"),
        (break_decision, "decision exactly when its window ended"),
        (break_no_ai, "suggestions off"),
        (break_prompt_versions, "Prompt version numbers"),
    ]

    # Each broken copy of a valid record fails to load, and the load names what is wrong.
    for breaker, message in breakers:
        data = json.loads(json.dumps(drawing_to_dict(build_record())))
        breaker(data)
        refusal = read_refusal(lambda: drawing_from_dict(data), InvalidRecordError)
        assert message in refusal, f"Expected {message!r} after {breaker.__name__}, got {refusal!r}"


@pytest.mark.sanity
def test_decide_reveal_matches_decide_follow_on_stored_scores() -> None:
    """
    A reveal's decision recomputes from its window's stored scores, any rule applies, and an empty window is undetermined.
    """
    record = build_record()
    assert record.reveals is not None and record.rule is not None, "The record must hold its reveals and rule"
    dismissed, open_reveal = record.reveals

    # The recorded decision of the dismissed reveal recomputes, as followed from capture 6.
    decision = decide_reveal(record, dismissed, record.rule)
    assert decision == dismissed.decision and decision.result == FollowResult.FOLLOWED, f"Unexpected decision {decision}"
    assert decision.parts[0].deciding_capture == 6, f"Expected capture 6 to decide, got {decision.parts}"

    # A stricter rule changes the result, and a reveal without scored captures is undetermined.
    stricter = decide_reveal(record, dismissed, FollowRule(min_coverage=0.9))
    assert stricter.result == FollowResult.NOT_FOLLOWED, f"A stricter rule must change the result, got {stricter}"
    empty = replace(record, captures=tuple(replace(capture, reveal_scores=()) for capture in record.captures),
                    reveals=(replace(dismissed, decision=None, window=None), open_reveal))
    undecided = decide_reveal(empty, empty.reveals[1], PROVISIONAL_RULE)
    assert undecided.parts[0].reason == NO_USABLE_CAPTURE_REASON, f"Expected no usable capture, got {undecided}"
