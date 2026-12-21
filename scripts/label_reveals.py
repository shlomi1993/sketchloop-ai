"""
Shows each revealed piece with the drawing after it, records whether the person followed it, and compares with the rule.
"""

import argparse
import cv2
import json
import numpy as np

from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Final

from sketchloop.experiments import DrawingRecord, load_drawings
from sketchloop.experiments.drawings import RevealRecord, list_reveal_scores


LABELS_FILE: Final = "labels.json"  # Hand labels by reveal number, saved in each drawing's folder
LABEL_KEYS: Final = {"f": "followed", "n": "not_followed", "u": "unsure"}  # Key pressed for each label
SKIP_KEY: Final = "s"
BACK_KEY: Final = "b"
QUIT_KEY: Final = "q"
WINDOW_TITLE: Final = "Label revealed pieces"
DECIDED_RESULTS: Final = ("followed", "not_followed")  # Results a label and a decision can agree on


def read_gray(path: Path) -> np.ndarray:
    """
    Read a saved image as grayscale, refusing a missing or unreadable file.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Cannot read {path.name}. Check that the drawing folder is complete.")

    return image


def choose_later_capture(record: DrawingRecord, reveal: RevealRecord) -> int:
    """
    Choose the capture that shows what was drawn after the piece: its window's last scored capture, else its last capture.

    Args:
        record (DrawingRecord): Drawing holding the reveal.
        reveal (RevealRecord): Revealed piece.

    Returns:
        int: Number of a capture with a canvas.
    """
    # Prefer the window's last scored capture, then the window's last capture, then the drawing's last capture with a canvas.
    scored = [number for number, _ in list_reveal_scores(record, reveal.number)]
    with_canvas = [capture.number for capture in record.captures if capture.canvas is not None]
    window_end = reveal.window.last_capture if reveal.window is not None else None
    for number in (scored[-1] if scored else None, window_end, with_canvas[-1] if with_canvas else None):
        if number is not None and number in with_canvas:
            return number

    raise ValueError(f"Reveal {reveal.number} has no capture with a canvas to compare with.")


def tint(gray: np.ndarray, mask: np.ndarray, color_hex: str, opacity: float) -> np.ndarray:
    """
    Turn a grayscale canvas to color and paint the mask's pixels in the piece's color at the given opacity.
    """
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
    red, green, blue = (int(color_hex[index:index + 2], 16) for index in (1, 3, 5))
    painted = mask > 0
    image[painted] = (1 - opacity) * image[painted] + opacity * np.array([blue, green, red], np.float32)
    return image.astype(np.uint8)


def compose_review(baseline: np.ndarray, later: np.ndarray, mask: np.ndarray, color_hex: str, caption: str) -> np.ndarray:
    """
    Put the baseline with the piece painted on it beside the later capture with the piece faint, under a caption.

    Args:
        baseline (np.ndarray): Grayscale canvas the piece was revealed on.
        later (np.ndarray): Grayscale canvas of a later capture.
        mask (np.ndarray): Revealed piece, nonzero on its lines.
        color_hex (str): Piece color as #RRGGBB.
        caption (str): Line shown above the two canvases.

    Returns:
        np.ndarray: BGR review image.
    """
    # The piece shows fully on the baseline and faintly on the later capture, so drawn-over lines stand out.
    panels = np.hstack([tint(baseline, mask, color_hex, 0.9), np.full((baseline.shape[0], 8, 3), 255, np.uint8),
                        tint(later, mask, color_hex, 0.35)])
    header = np.full((40, panels.shape[1], 3), 255, np.uint8)
    cv2.putText(header, caption, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([header, panels])


def load_labels(drawing_folder: Path) -> dict[int, str]:
    """
    Read the drawing's hand labels by reveal number, or none before the first label.
    """
    path = drawing_folder / LABELS_FILE
    if not path.is_file():
        return {}

    return {int(number): label for number, label in json.loads(path.read_text(encoding="utf-8")).items()}


def save_labels(drawing_folder: Path, labels: dict[int, str]) -> None:
    """
    Write the drawing's hand labels by reveal number, replacing the file whole.
    """
    temporary = drawing_folder / f"{LABELS_FILE}.tmp"
    temporary.write_text(json.dumps({str(number): labels[number] for number in sorted(labels)}, indent=2), encoding="utf-8")
    temporary.replace(drawing_folder / LABELS_FILE)


def compare_labels(labels: dict[int, str], decisions: dict[int, str]) -> Counter[tuple[str, str]]:
    """
    Count each pair of hand label and decided result over the reveals that have both.
    """
    return Counter((labels[number], decisions[number]) for number in labels if number in decisions)


def describe_agreement(pairs: Counter[tuple[str, str]]) -> str:
    """
    Sum up in one line how often the rule agreed with the hand labels where both decided.
    """
    labeled = {(label, result): count for (label, result), count in pairs.items() if label in DECIDED_RESULTS}
    decided = sum(count for (_, result), count in labeled.items() if result in DECIDED_RESULTS)
    agreed = sum(count for (label, result), count in labeled.items() if label == result)
    undetermined = sum(labeled.values()) - decided
    return f"agreed on {agreed} of {decided} decided pieces, undetermined on {undetermined} labeled pieces"


def label_drawing(drawing_folder: Path, record: DrawingRecord, show: Callable[[np.ndarray], str]) -> bool:
    """
    Show each reveal of a drawing and save the label pressed for it, until every reveal is seen or the person quits.

    Args:
        drawing_folder (Path): Folder of the drawing.
        record (DrawingRecord): The drawing.
        show (Callable[[np.ndarray], str]): Shows a review image and returns the key pressed.

    Returns:
        bool: Whether the person quit.
    """
    labels, reveals, index = load_labels(drawing_folder), record.reveals, 0
    while index < len(reveals):
        # Show the piece on its baseline beside the later capture, with its current label.
        reveal = reveals[index]
        later = choose_later_capture(record, reveal)
        canvases = {capture.number: capture.canvas for capture in record.captures if capture.canvas is not None}
        if reveal.baseline_capture not in canvases:
            raise ValueError(f"Reveal {reveal.number}'s baseline capture has no canvas. Check the drawing record.")

        baseline = read_gray(drawing_folder / canvases[reveal.baseline_capture].path)
        mask = read_gray(drawing_folder / reveal.mask.path)
        label = labels.get(reveal.number, "unlabeled")
        caption = f"Reveal {reveal.number}/{len(reveals)} {label}, {reveal.baseline_capture} to {later}, keys f n u s b q"
        key = show(compose_review(baseline, read_gray(drawing_folder / canvases[later].path), mask, reveal.color, caption))

        # A label key saves and moves on, skip and back move, quit stops after saving, and unknown keys stay on the reveal.
        if key == QUIT_KEY:
            return True

        if key in LABEL_KEYS:
            labels[reveal.number] = LABEL_KEYS[key]
            save_labels(drawing_folder, labels)
            index += 1
        elif key == SKIP_KEY:
            index += 1
        elif key == BACK_KEY:
            index = max(0, index - 1)
    return False


def show_in_window(image: np.ndarray) -> str:
    """
    Show the image in an OpenCV window and wait for a key, quitting cleanly if the window is closed.
    """
    cv2.imshow(WINDOW_TITLE, image)
    code = cv2.waitKey(0)
    return QUIT_KEY if code < 0 else chr(code & 0xFF).lower()


def report(drawings: Iterable[tuple[Path, DrawingRecord]]) -> list[str]:
    """
    List each labeled reveal with its recorded decision, and the agreement over all drawings.
    """
    lines, pairs = [], Counter()
    for folder, record in drawings:
        labels = load_labels(folder)
        decisions = {reveal.number: reveal.decision.result for reveal in record.reveals if reveal.decision is not None}
        for number in sorted(labels):
            decided = decisions.get(number, "not yet")
            lines.append(f"drawing {record.number} reveal {number}: labeled {labels[number]}, decided {decided}")
        pairs += compare_labels(labels, decisions)
    lines.append(f"Overall: {describe_agreement(pairs)}.")
    return lines


def main(argv: list[str] | None = None) -> int:
    """
    Label a session's revealed pieces in a window, or only report the labels with --report.

    Args:
        argv (list[str] | None, optional): Command-line arguments, or None for sys.argv. Defaults to None.

    Returns:
        int: Exit code, 0 on success.
    """
    parser = argparse.ArgumentParser(description="Label each revealed piece as followed, not followed, or unsure, then compare with the recorded decisions.")  # noqa: E501
    parser.add_argument("session", type=Path, help="session folder under runs/, holding drawing-<n> folders")  # noqa: E501
    parser.add_argument("--report", action="store_true", help="print the labels and their agreement without opening a window")  # noqa: E501
    args = parser.parse_args(argv)

    # Load the session's drawings, then label them unless only a report was asked for.
    records, problems, _ = load_drawings(args.session)
    for problem in problems[:5]:
        print(f"Warning: {problem}")
    if len(problems) > 5:
        print(f"Warning: {len(problems) - 5} more problems, such as missing files.")
    drawings = [(args.session / f"drawing-{record.number}", record) for record in records]
    if not args.report:
        try:
            for folder, record in drawings:
                if label_drawing(folder, record, show_in_window):
                    break
        finally:
            cv2.destroyAllWindows()
    print("\n".join(report(drawings)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
