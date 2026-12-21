"""
Tests of the hand-labeling script for revealed pieces: the later capture, the review image, saved labels, and agreement.
"""

import cv2
import numpy as np
import pytest

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from label_reveals import (choose_later_capture, compare_labels, compose_review, describe_agreement, label_drawing, load_labels,
                           report)


def make_capture(number: int, canvas: bool = True, scored_reveals: tuple[int, ...] = ()) -> SimpleNamespace:
    """
    Build a stand-in capture with an optional canvas, scored against the given reveals.
    """
    return SimpleNamespace(number=number, canvas=SimpleNamespace(path=f"captures/capture-{number:04d}.png") if canvas else None,
                           reveal_scores=tuple(SimpleNamespace(suggestion=reveal) for reveal in scored_reveals))


def make_reveal(number: int, baseline: int, last_capture: int | None, result: str | None = None) -> SimpleNamespace:
    """
    Build a stand-in reveal with a window ending at the given capture and an optional decided result.
    """
    window = SimpleNamespace(last_capture=last_capture) if last_capture is not None else None
    decision = SimpleNamespace(result=result) if result is not None else None
    return SimpleNamespace(number=number, baseline_capture=baseline, window=window, decision=decision, color="#0072B2",
                           mask=SimpleNamespace(path=f"reveals/reveal-{number}/revealed.png"))


def write_drawing(folder: Path, captures: list[SimpleNamespace], reveals: list[SimpleNamespace]) -> SimpleNamespace:
    """
    Write blank canvases and a square mask for each reveal into the folder, and return a stand-in drawing record.
    """
    (folder / "captures").mkdir(parents=True)
    for capture in captures:
        if capture.canvas is not None:
            cv2.imwrite(str(folder / capture.canvas.path), np.full((60, 80), 255, np.uint8))
    for reveal in reveals:
        (folder / reveal.mask.path).parent.mkdir(parents=True)
        mask = np.zeros((60, 80), np.uint8)
        mask[20:40, 30:50] = 255
        cv2.imwrite(str(folder / reveal.mask.path), mask)
    return SimpleNamespace(number=1, captures=captures, reveals=reveals)


@pytest.mark.sanity
def test_later_capture_prefers_the_last_scored_one_then_the_window_end() -> None:
    """
    The later capture is the window's last scored capture, else its last capture, else the drawing's last canvas.
    """
    captures = [make_capture(1), make_capture(2, scored_reveals=(1,)), make_capture(3, scored_reveals=(1,)), make_capture(4),
                make_capture(5, canvas=False)]
    record = SimpleNamespace(captures=captures)

    # A scored capture wins over the window's end.
    later = choose_later_capture(record, make_reveal(1, 1, 4))
    assert later == 3, f"Expected the last scored capture 3, got {later}"

    # Without scores, the window's end is used, and without a window, the last capture with a canvas.
    later = choose_later_capture(record, make_reveal(2, 1, 4))
    assert later == 4, f"Expected the window's last capture 4, got {later}"
    later = choose_later_capture(record, make_reveal(2, 1, None))
    assert later == 4, f"Expected the last capture with a canvas 4, got {later}"


@pytest.mark.sanity
def test_review_puts_the_painted_piece_beside_the_later_capture() -> None:
    """
    The review image is both canvases side by side under a header, with the piece painted in its color.
    """
    canvas = np.full((60, 80), 255, np.uint8)
    mask = np.zeros((60, 80), np.uint8)
    mask[10:20, 10:20] = 255
    review = compose_review(canvas, canvas, mask, "#FF0000", "caption")

    # The size is the header over two canvases and a gap.
    assert review.shape == (100, 168, 3), f"Expected a 100 x 168 review, got {review.shape}"

    # The piece is strongly red on the baseline and faintly red on the later capture.
    baseline_pixel, later_pixel = review[55, 15], review[55, 88 + 15]
    assert baseline_pixel[2] > 200 and baseline_pixel[1] < 60, f"Expected a strong red piece, got {baseline_pixel}"
    assert 120 < later_pixel[1] < 200, f"Expected a faint red piece, got {later_pixel}"


@pytest.mark.sanity
def test_agreement_counts_only_pieces_both_decided() -> None:
    """
    Agreement counts pieces labeled and decided either way, and counts undetermined decisions apart.
    """
    labels = {1: "followed", 2: "not_followed", 3: "followed", 4: "unsure", 5: "followed"}
    decisions = {1: "followed", 2: "followed", 3: "undetermined", 4: "followed"}
    pairs = compare_labels(labels, decisions)

    # Reveal 5 has no decision, so it is left out.
    assert sum(pairs.values()) == 4, f"Expected four labeled and decided pieces, got {pairs}"

    # One of two decided pieces agrees, one is undetermined, and the unsure label is left out.
    summary = describe_agreement(pairs)
    assert summary == "agreed on 1 of 2 decided pieces, undetermined on 1 labeled pieces", f"Unexpected summary: {summary}"
    assert describe_agreement(Counter()) == "agreed on 0 of 0 decided pieces, undetermined on 0 labeled pieces", "Expected zeros"


@pytest.mark.sanity
def test_labeling_saves_keys_moves_back_and_quits(tmp_path: Path) -> None:
    """
    Label keys save labels by reveal, back returns to the previous piece, and quit stops with the labels kept.
    """
    reveals = [make_reveal(1, 1, 2, "followed"), make_reveal(2, 1, 2, "undetermined"), make_reveal(3, 1, 2)]
    record = write_drawing(tmp_path, [make_capture(1), make_capture(2)], reveals)
    # Each key answers the piece on screen, unknown keys stay on the reveal, skip advances, back returns, and quit stops.
    keys, shown = iter(["x", "f", "s", "b", "n", "b", "u", "q"]), []
    quit_early = label_drawing(tmp_path, record, lambda image: shown.append(image.shape) or next(keys))
    assert quit_early, "Expected the quit key to stop labeling"
    assert len(shown) == 8, f"Expected eight review images including the ignored key and skip, got {len(shown)}"

    # The second label overwrote the first press on reveal 2, and the third piece stays unlabeled.
    labels = load_labels(tmp_path)
    assert labels == {1: "followed", 2: "unsure"}, f"Unexpected labels: {labels}"

    # The report lists both labels and their agreement.
    lines = report([(tmp_path, record)])
    assert lines[-1] == "Overall: agreed on 1 of 1 decided pieces, undetermined on 0 labeled pieces.", f"Got {lines}"
