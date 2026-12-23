"""
Replays saved drawings to show how the sketching light, the sketch change reset, the follow rule, and line targets would act.
"""

import argparse
import cv2
import numpy as np

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Final

from sketchloop.candidates.pool import ACTIVITY_STROKE_PIXELS, CandidateScheduler, PoolPolicy
from sketchloop.candidates.reveal import RevealParams, fill_lasso, find_hidden_area, find_sketch_strokes
from sketchloop.candidates.runner import count_moved_stroke_pixels, measure_sketch_change
from sketchloop.experiments import DrawingRecord, RevealRecord, load_drawings
from sketchloop.experiments.drawings import decide_reveal, list_reveal_scores
from sketchloop.follow import (PROVISIONAL_RULE, AlignedStrokeFollowDetector, CaptureScores, FollowResult, decide_follow,
                               find_occluders, make_ellipse)
from sketchloop.line_parts import LinePartParams
from sketchloop.outlines import draw_new_outlines, trace_outlines
from sketchloop.preprocessing import decode_grayscale


ACTIVITY_THRESHOLDS: Final = (20, ACTIVITY_STROKE_PIXELS, 80, 160, 320)  # Stroke pixels a frame must change to count as drawing
RESET_SHARES: Final = (0.3, 0.4, 0.5, 0.6, 0.7)  # Shares of the sketch changed between pauses that would reset the pool
SETTLE_GAP_FACTOR: Final = 1.05  # Settle window over the gap between saved captures, which are sparser than live frames
RULE_VARIANTS: Final = {  # Follow rules to compare with the provisional one, by name
    "provisional": PROVISIONAL_RULE,
    "coverage 0.25": replace(PROVISIONAL_RULE, min_coverage=0.25),
    "coverage 0.45": replace(PROVISIONAL_RULE, min_coverage=0.45),
    "precision 0.3": replace(PROVISIONAL_RULE, min_precision=0.3),
    "precision 0.5": replace(PROVISIONAL_RULE, min_precision=0.5),
}


@dataclass(frozen=True, slots=True)
class Frame:
    """
    One saved capture's strokes and hidden area, at its time in the drawing.
    """
    capture: int  # Capture number
    seconds: float  # Seconds from the drawing's start
    strokes: np.ndarray  # Stroke mask, nonzero where drawn
    hidden: np.ndarray  # Hands and shadows, true where hidden


def read_gray(path: Path) -> np.ndarray | None:
    """
    Read a saved image as grayscale, or None when it is missing.
    """
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None


def load_frames(drawing_folder: Path, record: DrawingRecord) -> list[Frame]:
    """
    Find the strokes and hidden area of every capture whose canvas is still saved, in capture order.
    """
    frames = []
    for capture in record.captures:
        # Skip a capture without a canvas, and read its filled mask when it has one.
        canvas = read_gray(drawing_folder / capture.canvas.path) if capture.canvas is not None else None
        if canvas is None:
            continue

        filled = read_gray(drawing_folder / capture.filled.path) if capture.filled is not None else None
        strokes = find_sketch_strokes(canvas, filled)
        frames.append(Frame(capture.number, capture.seconds_since_start, strokes, find_occluders(canvas)))
    return frames


def measure_activity(frames: Sequence[Frame]) -> list[int]:
    """
    Count the stroke pixels that moved from each frame to the next, outside hands and shadows, as the sketching light does.
    """
    return [count_moved_stroke_pixels(previous.strokes, current.strokes, previous.hidden | current.hidden)
            for previous, current in zip(frames, frames[1:])]


def find_settles(frames: Sequence[Frame], moved: Sequence[int], threshold: int) -> list[int]:
    """
    Find the frames where the sketch settles, with the live scheduler and a settle window wide enough for the saved captures.

    Args:
        frames (Sequence[Frame]): Frames in order.
        moved (Sequence[int]): Moved stroke pixels from each frame to the next.
        threshold (int): Moved pixels above which a frame counts as drawing.

    Returns:
        list[int]: Indexes of the frames where the sketch settles.
    """
    # Widen the settle window to the usual gap between saved captures, since live frames come far more often, and a missing
    # stretch of captures should not widen it.
    gaps = [current.seconds - previous.seconds for previous, current in zip(frames, frames[1:])]
    settle_seconds = max(PoolPolicy().settle_seconds, SETTLE_GAP_FACTOR * float(np.median(gaps)) if gaps else 0.0)
    scheduler = CandidateScheduler(PoolPolicy(settle_seconds=settle_seconds))
    settles = []
    for index, frame in enumerate(frames):
        active = index > 0 and moved[index - 1] > threshold
        if scheduler.observe(frame.seconds, active=active, has_strokes=bool(frame.strokes.any())):
            settles.append(index)
    return settles


def find_resets(frames: Sequence[Frame], settles: Sequence[int], shares: Sequence[float],
                min_changed_pixels: int) -> dict[float, list[int]]:
    """
    List, for each reset share, the captures whose settle would reset the pool against the previous settle.

    Args:
        frames (Sequence[Frame]): Frames in order.
        settles (Sequence[int]): Indexes of the frames where the sketch settles.
        shares (Sequence[float]): Shares of the sketch changed that would reset the pool.
        min_changed_pixels (int): Fewest changed stroke pixels that reset the pool.

    Returns:
        dict[float, list[int]]: Capture numbers that would reset, by share.
    """
    resets: dict[float, list[int]] = {share: [] for share in shares}
    for before, after in zip(settles, settles[1:]):
        # Compare each settle with the previous one that had strokes, as the runner does.
        if not frames[before].strokes.any():
            continue

        share, changed = measure_sketch_change(frames[before].strokes, frames[before].hidden, frames[after].strokes,
                                               frames[after].hidden)
        for limit in shares:
            if share >= limit and changed >= min_changed_pixels:
                resets[limit].append(frames[after].capture)
    return resets


def compare_rules(record: DrawingRecord) -> dict[str, Counter[str]]:
    """
    Decide each ended reveal under every rule variant, counting the results.
    """
    ended = [reveal for reveal in record.reveals or () if reveal.window is not None]
    counts: dict[str, Counter[str]] = {}
    for name, rule in RULE_VARIANTS.items():
        counts[name] = Counter([str(decide_reveal(record, reveal, rule).result) for reveal in ended])
    return counts


def rebuild_reveal_params(recorded: Mapping[str, Any]) -> RevealParams:
    """
    Rebuild the reveal settings a drawing recorded, keeping the defaults for any it did not record.
    """
    lines = LinePartParams(**{field.name: recorded[f"extract_{field.name}"] for field in fields(LinePartParams)
                              if f"extract_{field.name}" in recorded})
    names = [field.name for field in fields(RevealParams) if field.name != "lines"]
    values = {name: recorded[name] for name in names if name in recorded}
    return RevealParams(**values, lines=lines)


def read_bytes(path: Path) -> bytes | None:
    """
    Read a saved file's bytes, or None when it is missing.
    """
    return path.read_bytes() if path.is_file() else None


def find_line_target(drawing_folder: Path, record: DrawingRecord, reveal: RevealRecord, params: RevealParams) -> bytes | None:
    """
    Trace a revealed image's new lines inside its lasso on the baseline canvas, as a drawing now scores an image piece.

    Args:
        drawing_folder (Path): Folder holding the drawing's files.
        record (DrawingRecord): Drawing holding the reveal.
        reveal (RevealRecord): Image piece to rescore.
        params (RevealParams): The drawing's reveal settings.

    Returns:
        bytes | None: PNG bytes of the target, an empty PNG when too few lines are new, or None when files are missing.
    """
    # The baseline canvas, its filled area, and the revealed candidate's files.
    baseline = record.captures[reveal.baseline_capture - 1]
    candidate = (record.candidates or ())[reveal.candidate - 1]
    canvas = read_gray(drawing_folder / baseline.canvas.path) if baseline.canvas else None
    filled = read_gray(drawing_folder / baseline.filled.path) if baseline.filled else None
    output = cv2.imread(str(drawing_folder / candidate.output.path), cv2.IMREAD_COLOR)
    sketch = read_gray(drawing_folder / candidate.model_input.path)
    if canvas is None or output is None or sketch is None:
        return None

    # The visible lasso, the strokes, and the image's traced lines, as the drawing finds them.
    left, top, width, height = candidate.canvas_box
    outlines = trace_outlines(output[top:top + height, left:left + width], sketch)
    unseen = cv2.dilate(find_hidden_area(canvas, filled).astype(np.uint8), make_ellipse(params.attach_distance_pixels))
    lasso = (record.lassos or ())[reveal.lasso - 1]
    area = cv2.bitwise_and(fill_lasso(lasso.points, record.canvas_width, record.canvas_height), cv2.bitwise_not(unseen * 255))
    target = draw_new_outlines(outlines, find_sketch_strokes(canvas, filled), area, params.lines)
    target = target if cv2.countNonZero(target) >= params.min_reveal_pixels else np.zeros_like(target)
    return cv2.imencode(".png", target)[1].tobytes()


def rescore_with_line_targets(drawing_folder: Path, record: DrawingRecord) -> list[tuple[int, str, str]]:
    """
    Rescore each ended image piece against its image's new lines, beside the decision the drawing recorded.

    Args:
        drawing_folder (Path): Folder holding the drawing's files.
        record (DrawingRecord): Drawing to rescore.

    Returns:
        list[tuple[int, str, str]]: Each rescored reveal's number, recorded result, and result with its line target.
    """
    assert record.candidate_method is not None and record.rule is not None, "Only a drawing with hidden candidates has pieces."
    params = rebuild_reveal_params(record.candidate_method.params)
    detector = AlignedStrokeFollowDetector()
    results = []
    for reveal in record.reveals or ():
        if reveal.window is None or reveal.target is not None or params.show_outlines:
            continue  # Open, newer, or outline pieces already score lines

        target = find_line_target(drawing_folder, record, reveal, params)
        if target is None:
            continue  # The image or canvas files are missing

        assert reveal.decision is not None, "An ended piece has its decision."

        # A blank target leaves nothing to follow, and any other target is scored on the window's captures again.
        if not cv2.countNonZero(decode_grayscale(target)):
            results.append((reveal.number, str(reveal.decision.result), f"{FollowResult.UNDETERMINED} (no lines)"))
            continue  # Nothing to score

        baseline = record.captures[reveal.baseline_capture - 1]
        baseline_canvas = read_bytes(drawing_folder / baseline.canvas.path) if baseline.canvas else None
        assert baseline_canvas is not None, "A traced target was read from the baseline canvas."
        baseline_filled = read_bytes(drawing_folder / baseline.filled.path) if baseline.filled else None
        window = []
        for number, recorded in list_reveal_scores(record, reveal.number):
            capture = record.captures[number - 1]
            canvas = read_bytes(drawing_folder / capture.canvas.path) if capture.canvas else None
            if canvas is None:
                continue  # The capture's canvas was not saved

            filled = read_bytes(drawing_folder / capture.filled.path) if capture.filled else None
            alignment, new_pixels, parts = detector.score(baseline_canvas, canvas, (target,), baseline_filled=baseline_filled,
                                                          capture_filled=filled)
            window.append((number, CaptureScores(suggestion=reveal.number, seconds_since_shown=recorded.seconds_since_shown,
                                                 alignment=alignment, new_stroke_pixels=new_pixels, parts=parts)))
        decision = decide_follow(window, 1, record.rule, detector.method)
        results.append((reveal.number, str(reveal.decision.result), str(decision.result)))
    return results


def replay(drawing_folder: Path, record: DrawingRecord) -> list[str]:
    """
    Describe how the sketching light, the reset, and the follow rule would act on one drawing at other values.
    """
    frames = load_frames(drawing_folder, record)
    lines = [f"Drawing {record.number}: {len(frames)} of {len(record.captures)} captures with a saved canvas."]
    if len(frames) < 2:
        return lines

    # The share of frame steps that light the sketching light at each activity threshold.
    moved = measure_activity(frames)
    for threshold in ACTIVITY_THRESHOLDS:
        share = sum(pixels > threshold for pixels in moved) / len(moved)
        lines.append(f"  light at {threshold} px: on for {share:.0%} of steps")

    # The settles at the live threshold, and the captures each reset share would reset at.
    settles = find_settles(frames, moved, ACTIVITY_STROKE_PIXELS)
    lines.append(f"  settles: {len(settles)}, at captures {[frames[index].capture for index in settles]}")
    for share, captures in find_resets(frames, settles, RESET_SHARES, PoolPolicy().change_threshold_pixels).items():
        lines.append(f"  reset at share {share}: {len(captures)} times, at captures {captures}")

    # Each follow rule's results, and how image pieces decide when scored against the image's new lines.
    if record.follow_detector is not None and any(reveal.window is not None for reveal in record.reveals or ()):
        for name, results in compare_rules(record).items():
            counts = ", ".join(f"{result} {count}" for result, count in sorted(results.items()))
            lines.append(f"  rule {name}: {counts}")
        rescored = rescore_with_line_targets(drawing_folder, record)
        if rescored:
            changes = Counter(f"{before} -> {after}" for _, before, after in rescored)
            lines.append(f"  with line targets: {', '.join(f'{change} {count}' for change, count in sorted(changes.items()))}")
            changed = [(number, before, after) for number, before, after in rescored if before != after.split()[0]]
            lines += [f"    reveal {number}: {before} -> {after}" for number, before, after in changed]
    return lines


def main(argv: list[str] | None = None) -> int:
    """
    Replay every drawing of a session and print what each setting would have done.

    Args:
        argv (list[str] | None, optional): Command-line arguments, or None for sys.argv. Defaults to None.

    Returns:
        int: Exit code, 0 on success.
    """
    parser = argparse.ArgumentParser(description="Replay a session's saved drawings to compare the sketching light, the sketch change reset, and the follow rule at other values. The sheet's cut is not saved, so a sheet found anew counts as drawing here.")  # noqa: E501
    parser.add_argument("session", type=Path, help="session folder under runs/, holding drawing-<n> folders")  # noqa: E501
    args = parser.parse_args(argv)

    # Replay each drawing, noting how many files are missing rather than listing each one.
    records, problems, _ = load_drawings(args.session)
    if problems:
        print(f"Warning: {len(problems)} problems, such as missing files. Missing captures are skipped.")
    for record in records:
        print("\n".join(replay(args.session / f"drawing-{record.number}", record)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
