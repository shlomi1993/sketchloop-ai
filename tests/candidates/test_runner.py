"""
Tests of the candidate runner: its jobs, pool upkeep, deferred reveals, failures, and closing, stepped with a fake clock.
"""

import cv2
import numpy as np
import pytest
import threading

from collections.abc import Callable
from typing import Final

from sketchloop.candidates import CandidateGenerator, CandidateRequest, GeneratedCandidate
from sketchloop.candidates.generators.fake import FakeCandidateGenerator, build_instruction
from sketchloop.candidates.pool import DropReason, JobKind, PoolPolicy
from sketchloop.candidates.reveal import RevealParams
from sketchloop.candidates.runner import CandidateRunner, LiveFrame, RunnerState, count_moved_stroke_pixels
from sketchloop.capture import CapturedSketch, encode_frame
from sketchloop.domain import SketchSource
from sketchloop.drawing import GuidedDrawing
from sketchloop.experiments import CandidateEventKind, LassoStatus, MemoryStore, RevealRequest, WindowEnd
from sketchloop.follow import AlignedStrokeFollowDetector
from sketchloop.pausing import pass_step
from sketchloop.preprocessing import make_paper_canvas


LOWER_LASSO: Final = ((170, 225), (330, 225), (330, 340), (170, 340))  # Below the sheet's rectangle, where the fake adds a ring
PartDrawer = Callable[[np.ndarray, bytes], np.ndarray]


class FakeClock:
    """
    Test clock for the runner that moves only when the test advances it.
    """

    def __init__(self) -> None:
        """
        Start the clock at zero.
        """
        self.now = 0.0

    def __call__(self) -> float:
        """
        Return the current time.
        """
        return self.now


def start_runner(generator: CandidateGenerator, take_frame: Callable[[], LiveFrame | None] | None = None,
                 policy: PoolPolicy = PoolPolicy()) -> tuple[GuidedDrawing, CandidateRunner, FakeClock]:
    """
    Start a hidden-candidate drawing in memory and its runner with a fake clock, seeds counting from 0, and optional frames.
    """
    drawing = GuidedDrawing(MemoryStore(), "session", 1, generator, canvas_width=512, canvas_height=360,
                            save_interval_seconds=2.0, initial_prompt="a car", pool_policy=policy)
    clock = FakeClock()
    seeds = iter(range(1000))
    runner = CandidateRunner(generator, drawing, policy, RevealParams(), AlignedStrokeFollowDetector(), clock=clock,
                             draw_seed=lambda: next(seeds), take_frame=take_frame or (lambda: None))
    return drawing, runner, clock


def wait_in_lasso(drawing: GuidedDrawing, runner: CandidateRunner, captured: CapturedSketch,
                  reveal: Callable[..., object] | None = None) -> int:
    """
    Draw a lasso below the rectangle, try the pool, and let the lasso wait when nothing was revealed, returning its number.
    """
    capture, canvas = drawing.take_reveal_capture(captured, source=SketchSource.UPLOAD, rotation=0)
    lasso = drawing.record_lasso(LOWER_LASSO, capture.number).number
    shown = drawing.reveal(lasso, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas,
                           candidates=runner.snapshot())
    if shown is None:
        runner.wait_for_lasso(lasso, capture.number, canvas)

    return lasso


def observe_for_two_seconds(runner: CandidateRunner, clock: FakeClock, captured: CapturedSketch) -> None:
    """
    Observe the capture's paper canvas five times, half a second apart, which settles it.
    """
    canvas = make_paper_canvas(captured.payload, 0, 512, 360)
    for _ in range(5):
        runner.observe(canvas)
        clock.now += 0.5


def observe_once(runner: CandidateRunner, captured: CapturedSketch) -> None:
    """
    Observe the capture's paper canvas once, which lets a runner waiting for strokes take jobs.
    """
    runner.observe(make_paper_canvas(captured.payload, 0, 512, 360))


def list_events(drawing: GuidedDrawing) -> list[tuple[CandidateEventKind, JobKind | None, DropReason | None]]:
    """
    List the drawing's candidate events by kind, job, and drop reason.
    """
    return [(event.kind, event.job, event.reason) for event in drawing.record.candidate_events]


@pytest.mark.slow
def test_runner_keeps_the_pool_full_and_replaces_stale_candidates(sheet_frame: np.ndarray, sheet_capture: CapturedSketch,
                                                                  blank_capture: CapturedSketch) -> None:
    """
    No job runs before strokes, stale candidates stay until newer ones replace them, misaligned first, and a Guidance edit
    refreshes the pool.
    """
    drawing, runner, clock = start_runner(FakeCandidateGenerator(), policy=PoolPolicy(pool_size=2))
    before_frames = [runner.step(), runner.step()]
    observe_for_two_seconds(runner, clock, blank_capture)
    blank_page = [runner.step(), runner.step()]
    before_strokes = drawing.record.candidate_events
    observe_for_two_seconds(runner, clock, sheet_capture)
    sheet_batch = [runner.step(), runner.step(), runner.step()]
    pool = runner.snapshot()

    # No candidate came from no frame or a blank page, and the first frame with strokes started the batch.
    assert before_frames == blank_page == [False, False], f"Expected no job before strokes, got {before_frames}, {blank_page}"
    assert before_strokes == (), f"Expected no candidate before strokes, got {before_strokes}"
    # The sheet's first canvas is the source, since a sheet found anew is not drawing.
    assert sheet_batch == [True, True, False], f"Expected the rectangle's batch, got steps {sheet_batch}"
    source_seconds = pool[0].source_seconds
    assert abs(source_seconds - 2.0) < 0.5, f"The source must be the sheet's first canvas at 2 s, got {source_seconds}"

    # Draw a long new line far from the rectangle, watching the sketching light as it appears and settles.
    extended = sheet_frame.copy()
    cv2.line(extended, (90, 80), (90, 400), (30, 30, 30), 4)
    image, payload = encode_frame(extended)
    line_capture = CapturedSketch(image=image, payload=payload, capture_seconds=0.01)
    before_line = runner.describe().sketching
    observe_once(runner, line_capture)
    drawing_line = runner.describe().sketching
    observe_for_two_seconds(runner, clock, line_capture)
    line_batch = [runner.step(), runner.step(), runner.step()]

    # The sketching light is off before the line, on once it appears, and off a second after strokes stop changing.
    sketching = (before_line, drawing_line, runner.describe().sketching)
    assert sketching == (False, True, False), f"Expected the light off, on, then off, got {sketching}"

    # The line leaves the rectangle's candidates misaligned, so each stays until a new one replaces it.
    generated = (CandidateEventKind.GENERATED, JobKind.BATCH, None)
    misaligned = (CandidateEventKind.DROPPED, JobKind.BATCH, DropReason.MISALIGNED)
    expected = [generated, generated, generated, misaligned, generated, misaligned]
    assert line_batch == [True, True, False], f"Expected the line's batch, got steps {line_batch}"
    assert list_events(drawing) == expected, f"Unexpected events {list_events(drawing)}"
    idle = runner.describe()
    assert drawing.record.candidates == () and (idle.state, idle.job_kind) == (RunnerState.IDLE, None), f"Got {idle}"

    # A Guidance edit drops nothing at once, and once it settles its candidates replace the older version's one by one.
    version = drawing.save_guidance_prompt("two round wheels")
    runner.adopt_prompt(version, "two round wheels")
    clock.now += PoolPolicy().prompt_settle_seconds
    refreshed = [runner.step(), runner.step(), runner.step()]
    pool = runner.snapshot()
    old_prompt = (CandidateEventKind.DROPPED, JobKind.BATCH, DropReason.OLD_PROMPT)
    assert refreshed == [True, True, False] and list_events(drawing)[-4:] == [generated, old_prompt] * 2, "Expected two swaps"

    # The new candidates name the Initial prompt as the subject and the Guidance prompt as the part to add.
    instructions = {candidate.result.effective.prompt for candidate in pool}
    assert [candidate.prompt_version for candidate in pool] == [2, 2], f"Expected version-2 candidates, got {pool}"
    assert instructions == {build_instruction("a car", "two round wheels")}, f"Unexpected instructions {instructions}"


def test_runner_reveals_for_a_waiting_lasso_and_drops_its_pool_on_close(sheet_frame: np.ndarray, sheet_capture: CapturedSketch,
                                                                       draw_part_on_sheet: PartDrawer) -> None:
    """
    A lasso with nothing usable gets a candidate made for it, revealed on the newest frame on arrival, and closing drops the pool.
    """
    stroke = np.zeros((360, 512), dtype=np.uint8)
    cv2.line(stroke, (190, 322), (300, 322), 255, 3)
    drawn = draw_part_on_sheet(sheet_frame, cv2.imencode(".png", stroke)[1].tobytes())
    image, payload = encode_frame(drawn)
    newest = LiveFrame(captured=CapturedSketch(image=image, payload=payload, capture_seconds=0.01), source=SketchSource.UPLOAD,
                       rotation=0, frame_age_seconds=None)
    frames: list[LiveFrame] = []
    drawing, runner, clock = start_runner(FakeCandidateGenerator(), take_frame=lambda: frames[-1] if frames else None)
    lasso = wait_in_lasso(drawing, runner, sheet_capture)
    preparing = drawing.record.lassos[0].status
    observe_once(runner, sheet_capture)
    frames.append(newest)
    clock.now += 1.0
    runner.step()
    runner.step()
    runner.step()
    later = drawing.record_capture(newest.captured, source=SketchSource.UPLOAD, rotation=0)
    dropped = runner.close()
    record = drawing.finish(None)

    # The empty pool had nothing for the lasso, so it waited, and the candidate made for it was revealed first.
    reveal = record.reveals[0]
    assert (lasso, preparing, record.lassos[0].status) == (1, LassoStatus.PENDING, LassoStatus.REVEALED), "Expected a wait"
    assert reveal.shown_at > reveal.requested_at, f"A deferred reveal is shown after its lasso, got {reveal}"
    assert [candidate.job for candidate in record.candidates] == [JobKind.LASSO], "Expected only the lasso's candidate saved"

    # The piece's baseline is a capture of the newest frame, so the stroke drawn while the lasso waited is not new for it.
    assert (reveal.request, record.lassos[0].capture, reveal.baseline_capture) == (RevealRequest.LASSO, 1, 2), f"Got {reveal}"
    new_stroke_pixels = later.reveal_scores[0].new_stroke_pixels
    assert new_stroke_pixels < 40, f"A stroke drawn during the wait must not count as new, got {new_stroke_pixels} px"

    # Closing drops every pooled candidate as finished, which the finish saved with the generated events.
    assert [event.reason for event in dropped] == [DropReason.FINISHED] * 3, f"Unexpected close events {dropped}"
    kinds = [event.kind for event in record.candidate_events]
    assert kinds == [CandidateEventKind.GENERATED] * 3, f"Close events reach the record through the controller, got {kinds}"
    assert runner.close() == () and not runner.step(), "A closed runner must do nothing"


def test_runner_leaves_a_lasso_replaced_during_its_deferred_reveal(sheet_capture: CapturedSketch,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A newer lasso drawn while a deferred reveal runs keeps the older one cancelled and waits for its own candidate.
    """
    drawing, runner, clock = start_runner(FakeCandidateGenerator())
    wait_in_lasso(drawing, runner, sheet_capture)
    observe_once(runner, sheet_capture)
    reveal = drawing.reveal

    def draw_second_lasso_first(lasso: int, **options: object) -> object:
        """
        Record a second lasso that waits, as the page would while the runner reveals for the first, then reveal.
        """
        monkeypatch.setattr(drawing, "reveal", reveal)
        capture, canvas = drawing.take_reveal_capture(sheet_capture, source=SketchSource.UPLOAD, rotation=0)
        second = drawing.record_lasso(LOWER_LASSO, capture.number).number
        runner.wait_for_lasso(second, capture.number, canvas)
        return reveal(lasso, **options)

    monkeypatch.setattr(drawing, "reveal", draw_second_lasso_first)
    clock.now += 1.0
    runner.step()
    between = ([lasso.status for lasso in drawing.record.lassos], runner.describe().waiting_lasso)
    runner.step()
    statuses = [lasso.status for lasso in drawing.record.lassos]

    # The first lasso stayed cancelled, and the second kept waiting until its own job revealed a piece in it.
    assert between == ([LassoStatus.CANCELLED, LassoStatus.PENDING], 2), f"Unexpected state after the first job {between}"
    assert statuses == [LassoStatus.CANCELLED, LassoStatus.REVEALED], f"Unexpected lasso statuses {statuses}"
    revealed = [reveal.lasso for reveal in drawing.record.reveals]
    assert revealed == [2], f"Only lasso 2 may be revealed, got pieces in lassos {revealed}"


@pytest.mark.sanity
def test_runner_failures_make_it_unavailable_and_fail_the_waiting_lasso(sheet_capture: CapturedSketch) -> None:
    """
    Failed jobs are events, wait the retry delay, and after three in a row the runner is unavailable and the lasso failed.
    """
    drawing, runner, clock = start_runner(FakeCandidateGenerator(fail_on_seeds=frozenset(range(1000))))
    observe_once(runner, sheet_capture)
    first = runner.step()
    during_delay = runner.step()
    clock.now = 5.0
    runner.step()
    wait_in_lasso(drawing, runner, sheet_capture)
    clock.now = 10.0
    runner.step()
    status = runner.describe()

    # Each failure is an event with its error, and none is retried before the delay.
    assert (first, during_delay) == (True, False), f"Expected a failed job, then a pause, got {first}, {during_delay}"
    failed = [event for event in drawing.record.candidate_events if event.kind == CandidateEventKind.FAILED]
    jobs = [event.job for event in failed]
    assert jobs == [JobKind.BATCH, JobKind.BATCH, JobKind.LASSO], f"Expected three failed jobs, got {jobs}"
    expected = "CandidateGenerationError: The fake candidate generator fails on seed 0 by request."
    assert failed[0].message == expected, f"Unexpected message {failed[0].message}"

    # The runner reports why it is unavailable, and the waiting lasso failed.
    assert status.state == RunnerState.UNAVAILABLE and "fails on seed 2" in status.problem, f"Unexpected status {status}"
    assert drawing.record.lassos[0].status == LassoStatus.FAILED, f"Expected a failed lasso, got {drawing.record.lassos}"


@pytest.mark.sanity
@pytest.mark.parametrize("closed", [True, False], ids=["closed", "open"])
def test_runner_discards_a_result_that_arrives_after_close(closed: bool, sheet_capture: CapturedSketch,
                                                           gated_candidate_generator: FakeCandidateGenerator) -> None:
    """
    A generation still running when the runner closes finishes without adding a candidate or an event.
    """
    generator = gated_candidate_generator
    drawing, runner, _ = start_runner(generator)
    observe_once(runner, sheet_capture)
    stepping = threading.Thread(target=runner.step)
    stepping.start()
    try:
        assert generator.started.wait(10), "The generation must start"
        generating = runner.describe()
        dropped = runner.close() if closed else ()
    finally:
        generator.release.set()
        stepping.join(10)

    # The runner said it was generating a Start batch candidate, and only an open runner keeps the result.
    assert (generating.state, generating.job_kind) == (RunnerState.GENERATING, JobKind.BATCH), f"Got {generating}"
    assert dropped == (), f"Unexpected drops {dropped}"
    kept = (len(runner.snapshot()), len(drawing.record.candidate_events))
    assert kept == ((0, 0) if closed else (1, 1)), f"Expected {'nothing' if closed else 'one candidate'} kept, got {kept}"


@pytest.mark.sanity
def test_runner_reports_a_fault_after_generation_and_takes_the_next_job(sheet_capture: CapturedSketch,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """
    An error after a candidate was generated ends the job as failed, shows the problem, and the next job still runs.
    """
    drawing, runner, clock = start_runner(FakeCandidateGenerator())
    log = drawing.log_candidate_events
    faults = [RuntimeError("The event log broke.")]

    def break_once(events: object) -> None:
        """
        Raise the fault on the first call, then log as usual.
        """
        if faults:
            raise faults.pop()

        log(events)

    monkeypatch.setattr(drawing, "log_candidate_events", break_once)
    observe_once(runner, sheet_capture)
    faulted = runner.step()
    status = runner.describe()
    clock.now += PoolPolicy().retry_delay_seconds
    recovered = runner.step()
    after = runner.describe()

    # The runner stopped generating and named the fault, instead of reporting a job that never ends.
    assert faulted and (status.state, status.job_kind) == (RunnerState.IDLE, None), f"Unexpected status {status}"
    assert status.problem == "RuntimeError: The event log broke.", f"The fault must be reported, got {status.problem}"

    # After the retry delay the next job ran, and its candidate cleared the problem.
    kinds = [event.kind for event in drawing.record.candidate_events]
    assert recovered and kinds == [CandidateEventKind.GENERATED], f"Expected the next job generated, got {kinds}"
    assert after.problem is None, f"A generated candidate must clear the fault, got {after.problem}"


def test_sketching_light_follows_a_hand_on_the_sheet_but_not_a_moving_shadow(sheet_frame: np.ndarray,
                                                                               sheet_capture: CapturedSketch) -> None:
    """
    A dark shape moving over the paper or a sheet found anew leaves the sketching light off, a hand on the sheet lights it at
    once, and the light goes out a second after the hand leaves.
    """
    _, runner, clock = start_runner(FakeCandidateGenerator())
    observe_for_two_seconds(runner, clock, sheet_capture)

    # Paper beside the sheet joins its outline, so the sheet is found anew and the rectangle moves on the canvas.
    beside = sheet_frame.copy()
    cv2.rectangle(beside, (580, 250), (639, 330), tuple(int(level) for level in sheet_frame[70, 80]), -1)
    widened_canvas = make_paper_canvas(encode_frame(beside)[1], 0, 512, 360)
    runner.observe(widened_canvas)
    widened = runner.describe().sketching
    observe_for_two_seconds(runner, clock, sheet_capture)

    # A shadow arrives on the sheet as found before, then a hand is found on it.
    shadow = sheet_frame.copy()
    cv2.ellipse(shadow, (470, 330), (90, 60), 30, 0, 360, (120, 100, 90), -1)
    shadow_canvas = make_paper_canvas(encode_frame(shadow)[1], 0, 512, 360)
    runner.observe(shadow_canvas)
    shadow_arrived = runner.describe().sketching
    runner.observe(shadow_canvas, hand_on_sheet=True)
    hand_found = runner.describe().sketching
    observe_for_two_seconds(runner, clock, sheet_capture)

    # The light stays off as the sheet is found anew and as the shadow arrives, turns on with the hand, and is off a second
    # after the hand left.
    sketching = (widened, shadow_arrived, hand_found, runner.describe().sketching)
    assert sketching == (False, False, True, False), f"Expected the light off, off, on, then off, got {sketching}"


def redraw_sheet(sheet_frame: np.ndarray, draw: Callable[[np.ndarray], None]) -> CapturedSketch:
    """
    Capture the sheet with its rectangle wiped off and something else drawn on it instead.
    """
    frame = sheet_frame.copy()
    cv2.rectangle(frame, (200, 130), (420, 310), (215, 215, 215), -1)
    draw(frame)
    image, payload = encode_frame(frame)
    return CapturedSketch(image=image, payload=payload, capture_seconds=0.01)


@pytest.mark.slow
def test_a_much_changed_sketch_replaces_every_candidate_but_a_moved_drawing_does_not(sheet_frame: np.ndarray,
                                                                                     sheet_capture: CapturedSketch) -> None:
    """
    The rectangle moved a little between pauses keeps the pool, while a circle drawn in its place drops every candidate and
    every piece on screen, records the change, and starts a fresh batch.
    """
    drawing, runner, clock = start_runner(FakeCandidateGenerator(), policy=PoolPolicy(pool_size=2))
    observe_for_two_seconds(runner, clock, sheet_capture)
    [runner.step() for _ in range(3)]
    moved = redraw_sheet(sheet_frame, lambda frame: cv2.rectangle(frame, (232, 162), (412, 302), (30, 30, 30), 4))
    observe_for_two_seconds(runner, clock, moved)
    after_move = [event.kind for event in drawing.record.candidate_events]
    pool = runner.snapshot()
    capture, canvas = drawing.take_reveal_capture(moved, source=SketchSource.UPLOAD, rotation=0)
    lasso = drawing.record_lasso(((170, 225), (330, 225), (330, 340), (170, 340)), capture.number).number
    shown = drawing.reveal(lasso, request=RevealRequest.LASSO, baseline_capture=capture.number, canvas=canvas, candidates=pool)
    circle = redraw_sheet(sheet_frame, lambda frame: cv2.circle(frame, (320, 240), 150, (30, 30, 30), 4))
    observe_for_two_seconds(runner, clock, circle)
    reset_events = drawing.record.candidate_events[len(after_move):]
    emptied, status = runner.snapshot(), runner.describe()
    [runner.step() for _ in range(3)]

    # The moved rectangle is the same sketch, so no candidate is dropped for a changed sketch.
    assert CandidateEventKind.SKETCH_CHANGED not in after_move and len(pool) == 2, f"Unexpected reset after a move {after_move}"

    # The circle records its change share and drops both candidates, which leaves the pool empty until the fresh batch.
    change, *drops = reset_events
    assert change.kind == CandidateEventKind.SKETCH_CHANGED and change.change_share >= 0.5, f"Bad change event {change}"
    dropped = sorted((event.candidate, event.reason) for event in drops)
    expected = sorted((candidate.id, DropReason.SKETCH_CHANGED) for candidate in pool)
    assert dropped == expected and emptied == () and status.sketch_change[0] == 1, f"Expected the pool dropped, got {dropped}"

    # The piece shown before the change left the screen, its window ended by the changed sketch.
    ended = drawing.record.reveals[0].window
    assert shown is not None and drawing.visible_reveal_count == 0, "The changed sketch must clear the pieces on screen"
    assert ended is not None and ended.end == WindowEnd.SKETCH_CHANGED, f"Expected a sketch_changed end, got {ended}"

    # The fresh batch comes from the circle.
    batch = [(event.kind, event.job) for event in drawing.record.candidate_events[len(after_move) + len(reset_events):]]
    assert batch == [(CandidateEventKind.GENERATED, JobKind.BATCH)] * 2, f"Expected a fresh batch, got {batch}"


def test_a_candidate_made_while_the_sketch_changed_is_dropped(sheet_frame: np.ndarray, sheet_capture: CapturedSketch) -> None:
    """
    A candidate still being generated when the sketch changes too much is dropped as soon as it is made.
    """

    class ChangingGenerator(FakeCandidateGenerator):
        """
        Test-only generator that lets the sketch change while it generates its first candidate.
        """
        change_sketch: Callable[[], None] = staticmethod(lambda: None)

        def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
            """
            Change the sketch once, then generate as the fake does.
            """
            change, ChangingGenerator.change_sketch = ChangingGenerator.change_sketch, staticmethod(lambda: None)
            change()
            return super().generate(request, strokes_payload)

    drawing, runner, clock = start_runner(ChangingGenerator(), policy=PoolPolicy(pool_size=2))
    observe_for_two_seconds(runner, clock, sheet_capture)
    circle = redraw_sheet(sheet_frame, lambda frame: cv2.circle(frame, (320, 240), 150, (30, 30, 30), 4))
    ChangingGenerator.change_sketch = staticmethod(lambda: observe_for_two_seconds(runner, clock, circle))
    runner.step()

    # The first candidate came from the rectangle, so it is generated and then dropped, and the pool stays empty.
    kinds = [(event.kind, event.reason) for event in drawing.record.candidate_events]
    expected = [(CandidateEventKind.SKETCH_CHANGED, None), (CandidateEventKind.GENERATED, None),
                (CandidateEventKind.DROPPED, DropReason.SKETCH_CHANGED)]
    assert kinds == expected and runner.snapshot() == (), f"Expected the old sketch's candidate dropped, got {kinds}"


class SteppingGenerator(FakeCandidateGenerator):
    """
    Test-only generator that makes each image in three steps with the step gate between them, waiting after the first.
    """

    def __init__(self) -> None:
        """
        Start with no steps made and the first step not yet allowed to go on.
        """
        super().__init__()
        self.steps = 0
        self.first_step = threading.Event()
        self.go_on = threading.Event()

    def generate(self, request: CandidateRequest, strokes_payload: bytes) -> GeneratedCandidate:
        """
        Make three steps, signalling the first and waiting for the test before the gate, then generate as the fake does.
        """
        for step in range(3):
            self.steps += 1
            if step == 0:
                self.first_step.set()
                self.go_on.wait(10)
            pass_step()
        return super().generate(request, strokes_payload)


def start_held_step(generator: SteppingGenerator, runner: CandidateRunner) -> threading.Thread:
    """
    Run the runner's next job on a thread, pause it after the image's first step, and let it reach the gate.
    """
    generator.first_step.clear()
    generator.go_on.clear()
    stepping = threading.Thread(target=runner.step)
    stepping.start()
    assert generator.first_step.wait(10), "The image's first step must run"
    runner.set_paused(True)
    generator.go_on.set()
    return stepping


def test_pause_holds_an_image_between_its_steps_and_resume_goes_on_from_there(sheet_capture: CapturedSketch) -> None:
    """
    Pause holds the image being made after its current step, its progress stands still, Resume finishes it from there,
    and a reset while held stops it without a failure.
    """
    generator = SteppingGenerator()
    drawing, runner, clock = start_runner(generator)
    observe_once(runner, sheet_capture)
    stepping = start_held_step(generator, runner)
    threading.Event().wait(0.2)
    held = (generator.steps, runner.describe().job_seconds)
    clock.now += 5.0
    still_held = (generator.steps, runner.describe().job_seconds)
    runner.set_paused(False)
    stepping.join(10)

    # The image stopped after its first step for as long as the pause lasted, and the pause added nothing to its time.
    assert held == still_held == (1, 0.0), f"Expected the image held after one step, got {held} then {still_held}"

    # Resume made the remaining two steps, not a new image, and the candidate joined the pool with its work time only.
    status = runner.describe()
    finished = (generator.steps, status.pool_count, status.typical_job_seconds)
    assert finished == (3, 1, 0.0), f"Expected one image of three steps without the pause's time, got {finished}"

    # Closing the runner while an image is held stops it at the gate, with no failure recorded and nothing pooled.
    stepping = start_held_step(generator, runner)
    threading.Event().wait(0.2)
    runner.close()
    stepping.join(10)
    events = list_events(drawing)
    assert not stepping.is_alive() and generator.steps == 4, f"Expected the held image stopped, got {generator.steps} steps"
    assert events == [(CandidateEventKind.GENERATED, JobKind.BATCH, None)], f"Expected no failure, got {events}"


@pytest.mark.sanity
def test_moved_stroke_pixels_ignore_flicker_and_count_new_lines() -> None:
    """
    A line shifted by 1 px counts almost nothing, a new 50 px line counts its pixels, and one under a hand or shadow does not.
    """
    previous = np.zeros((100, 200), dtype=np.uint8)
    cv2.line(previous, (20, 50), (120, 50), 255, 2)
    shifted, extended = np.roll(previous, 1, axis=0), previous.copy()
    cv2.line(extended, (140, 20), (190, 20), 255, 2)

    # Flicker at a stroke's edge is not drawing, and a new line is.
    assert count_moved_stroke_pixels(previous, shifted) <= 5, f"A 1 px shift must count about 0, got {count_moved_stroke_pixels(previous, shifted)}"  # noqa: E501
    assert count_moved_stroke_pixels(previous, extended) >= 50, f"A new line must count, got {count_moved_stroke_pixels(previous, extended)}"  # noqa: E501

    # Strokes that appear or vanish under a hand or shadow are not drawing, while those beside it still count.
    hidden = np.zeros(previous.shape, dtype=bool)
    hidden[:40, 130:] = True
    counts = (count_moved_stroke_pixels(previous, extended, hidden), count_moved_stroke_pixels(previous, extended, ~hidden))
    assert counts[0] == 0 and counts[1] >= 50, f"Only strokes outside the hidden area must count, got {counts}"
