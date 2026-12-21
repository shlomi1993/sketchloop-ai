"""
Replays saved drawings to show how the sketching light, the sketch change reset, and the follow rule would act at other values.
"""

import argparse
import cv2
import numpy as np

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from label_reveals import compare_labels, describe_agreement, load_labels
from sketchloop.candidates.pool import ACTIVITY_STROKE_PIXELS, CandidateScheduler, PoolPolicy
from sketchloop.candidates.reveal import find_sketch_strokes
from sketchloop.candidates.runner import count_moved_stroke_pixels, measure_sketch_change
from sketchloop.experiments import DrawingRecord, load_drawings
from sketchloop.experiments.drawings import decide_reveal
from sketchloop.follow import PROVISIONAL_RULE, find_occluders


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


def compare_rules(record: DrawingRecord, labels: dict[int, str]) -> dict[str, tuple[Counter[str], Counter[tuple[str, str]]]]:
    """
    Decide each ended reveal under every rule variant, counting the results and their pairs with the hand labels.
    """
    ended = [reveal for reveal in record.reveals if reveal.window is not None]
    compared = {}
    for name, rule in RULE_VARIANTS.items():
        decisions = {reveal.number: str(decide_reveal(record, reveal, rule).result) for reveal in ended}
        compared[name] = (Counter(decisions.values()), compare_labels(labels, decisions))
    return compared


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

    # Each follow rule's results, and its agreement with any hand labels.
    if record.follow_detector is not None and any(reveal.window is not None for reveal in record.reveals):
        labels = load_labels(drawing_folder)
        for name, (results, pairs) in compare_rules(record, labels).items():
            counts = ", ".join(f"{result} {count}" for result, count in sorted(results.items()))
            agreement = f", {describe_agreement(pairs)}" if labels else ""
            lines.append(f"  rule {name}: {counts}{agreement}")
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
