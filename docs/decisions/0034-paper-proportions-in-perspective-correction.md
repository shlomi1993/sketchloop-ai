# ADR 0034: Use paper proportions in the guided canvas perspective correction

Status: accepted

## Context

The owner reported distorted drawing proportions when the camera views the paper at an angle and confirmed that the sheet is A4 (R01, R07, S01). The existing four-corner warp sizes its destination from the longest photographed horizontal and vertical edges. Those lengths include camera foreshortening, so turning the trapezoid into a rectangle does not restore physical proportions.

## Decision

For guided paper canvases, use the configured canvas width divided by height as the known paper ratio when warping the detected corners. The default 512 by 360 canvas, or its portrait counterpart, approximates A4 within 0.6%. Preserve at least the previous warp resolution before the final canvas resize. Apply the same transform to the paper outline when held geometry is used through a temporary occlusion.

Record `paper_aspect_ratio` and `paper_aspect_ratio_source` as `canvas` in the existing `isolate_paper` step. Existing records stay readable. The standalone generation preprocessing keeps its existing photographed-edge sizing, since it has no paper dimensions. No dependency, camera calibration, or storage schema is added.

## Consequences

Drawing proportions no longer follow foreshortened camera edge lengths when all four corners are detected. Canvas orientation and proportions must match the physical paper. Other paper formats need corresponding canvas dimensions. Four corners are still required for perspective correction. If corners cannot be found and no previous four-corner geometry is held, the existing tilt-and-crop fallback cannot correct foreshortening.

The existing preprocessing regression now checks a known rectangle under strong foreshortening in both directions and in landscape and portrait orientations. The 1.667 source ratio previously became 2.127 or 1.163, and now becomes 1.624 or 1.652 in the landscape checks. Detection, rasterization, and canvas rounding still introduce small errors. Real-camera proportions need a manual check after restart.
