"""
Tests for the suggestion sources the controller uses without knowing whether hidden images or a guide make them.
"""

import pytest

from typing import Any
from unittest.mock import Mock

from sketchloop.app.suggestions import GUIDE_LASSO_MESSAGE, GuideSuggestions, SUGGESTIONS_OFF_MESSAGE, count_sketch_resets
from sketchloop.candidates.reveal import InvalidLassoError
from sketchloop.candidates.runner import RunnerState
from sketchloop.domain import SketchLoopError
from sketchloop.guide import Guide, GuideStatus


def make_guide_status(**changes: Any) -> GuideStatus:
    """
    Provide a guide status between turns with one suggestion shown, changed as given.
    """
    fields: dict[str, Any] = {
        "thinking_seconds": None,
        "typical_turn_seconds": 2.0,
        "sketching": True,
        "shown": 1,
        "max_suggestions": 3,
        "turns": 4,
        "problem": None,
        "stopped": False,
    }
    return GuideStatus(**(fields | changes))


@pytest.mark.sanity
def test_sketch_resets_are_counted_from_the_latest_change() -> None:
    """
    A runner's resets after the sketch changed come from its latest change, and none before one.
    """
    counts = (count_sketch_resets(None), count_sketch_resets((3, 0.6)))
    assert counts == (0, 3), f"Expected 0 and 3 resets, got {counts}"


@pytest.mark.sanity
def test_guide_suggestions_route_page_actions_to_the_guide() -> None:
    """
    The guide refuses lassos and Another suggestion, hides a piece on a right click, and counts its resets.
    """
    guide, drawing = Mock(spec=Guide), Mock()
    guide.supports_focus = False
    guide.describe.return_value = make_guide_status()
    suggestions = GuideSuggestions(guide, drawing)

    # A lasso explains how to ask the guide, and Another suggestion is off.
    with pytest.raises(InvalidLassoError, match=GUIDE_LASSO_MESSAGE):
        suggestions.reveal_in_lasso(None, [[0, 0], [10, 0], [10, 10]])
    with pytest.raises(SketchLoopError, match=SUGGESTIONS_OFF_MESSAGE):
        suggestions.reveal_another(None, 1)

    # A right click on a suggestion hides it, and a follow-up dismiss_at at the same spot does not dismiss a second one.
    guide.dismiss_at.side_effect = ["suggestion-1", "suggestion-2", None]
    hits = (suggestions.hide_piece_at(5, 5), suggestions.dismiss_at(None, 5, 5), suggestions.dismiss_at(None, 5, 5),
            suggestions.hide_piece_at(90, 90))
    assert hits == (1, 1, 1, None), f"Expected one dismissal per click then a miss, got {hits}"
    calls = guide.dismiss_at.call_count
    assert calls == 3, f"Expected 3 guide calls across 2 clicks and a miss, got {calls}"

    # Pause, Guidance, and Reset reach the guide, and the status counts the reset.
    suggestions.set_paused(True)
    suggestions.set_guidance(2, "curved armrests")
    suggestions.reset()
    status = suggestions.describe()
    guide.set_paused.assert_called_with(True)
    guide.set_guidance.assert_called_with("curved armrests")
    assert status.guided and status.suggestion_resets == 1, f"Expected one guided reset, got {status}"
    assert status.state == RunnerState.IDLE and status.pool_count == 1, f"Expected an idle guide with one shown, got {status}"
    assert suggestions.find_newest_hidden_id() == "turn-4", "Expected the newest turn's ID"
