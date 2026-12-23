"""
Tests of the preprocessing steps on synthetic sketch photos.
"""

import cv2
import numpy as np
import pytest
import threading

from dataclasses import replace
from typing import Any

from sketchloop.capture import InvalidSketchError
from sketchloop.preprocessing import (SHEET_SWITCH_FRAMES, SheetGeometry, SheetStabilizer, decode_grayscale,
                                      extract_canvas_strokes, find_skeleton, make_paper_canvas, preprocess_minimally,
                                      preprocess_sketch)


# A4 in landscape at about 1 px per 0.42 mm, and the default guided sketching canvas.
SHEET_SIZE = (707, 500)
CANVAS_SIZE = (512, 360)


def make_noisy_scene() -> np.ndarray:
    """
    Build an upright webcam-like scene with a checkered tablecloth, paper running off the right edge, a hand, and a faint house.
    """
    rng = np.random.default_rng(0)
    rows, columns = np.indices((480, 640))
    scene = np.where((rows // 20 + columns // 20) % 2 == 0, 40, 90) + rng.integers(-10, 11, (480, 640))
    scene[60:420, 150:] = 220 + rng.integers(-4, 5, (360, 490))
    scene = scene.astype(np.uint8)
    cv2.ellipse(scene, (150, 240), (60, 35), 0, 0, 360, 60, -1)
    house = np.array([[330, 200], [400, 130], [470, 200], [470, 330], [330, 330]], dtype=np.int32)
    cv2.polylines(scene, [house], True, 170, 1)
    return scene


@pytest.mark.sanity
def test_preprocessing_crops_to_strokes_resizes_and_records_steps() -> None:
    """
    A page with one off-center rectangle is cropped around it and resized to 512 px, while minimal preprocessing keeps it whole.
    """
    page = np.full((600, 900), 210, dtype=np.uint8)
    cv2.rectangle(page, (500, 100), (700, 200), 30, 4)
    _, encoded = cv2.imencode(".png", page)

    result = preprocess_sketch(encoded.tobytes())
    processed = cv2.imdecode(np.frombuffer(result.payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)

    # Every preprocessing step is recorded in order.
    step_names = [step.name for step in result.steps]
    expected_steps = ["grayscale", "rotate", "isolate_paper", "extract_strokes", "crop_to_drawing", "thicken_strokes", "resize"]
    assert step_names == expected_steps, f"Unexpected steps {step_names}"

    # The crop starts just above and left of the rectangle.
    crop: dict[str, Any] = dict(result.steps[4].params)
    crop_hugs_strokes = crop["found"] and 480 <= crop["x"] < 500 and 80 <= crop["y"] < 100
    assert crop_hugs_strokes, f"Crop must hug the strokes, got {crop}"

    # The output is 512 px on its longer side and matches the recorded size.
    size_matches_record = processed.shape == (result.image.height, result.image.width) and max(processed.shape) == 512
    assert size_matches_record, f"Expected a 512 px grayscale image, got {processed.shape}"

    # The image reference names a grayscale PNG.
    image_ref_is_grayscale_png = result.image.path == "sketch.png" and result.image.mode == "L"
    assert image_ref_is_grayscale_png, f"Unexpected image ref {result.image}"

    # The minimal preprocessor records only grayscale, rotate, and resize, with the rotation applied.
    minimal = preprocess_minimally(encoded.tobytes(), rotation=90)
    step_names = [step.name for step in minimal.steps]
    assert step_names == ["grayscale", "rotate", "resize"], f"Unexpected steps {step_names}"
    assert minimal.steps[1].params == {"degrees_clockwise": 90}, f"Unexpected rotation {minimal.steps[1].params}"

    # The whole page is kept, turned upright, so the long side is now the height.
    turned = cv2.imdecode(np.frombuffer(minimal.payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert turned.shape == (512, 341), f"Expected the uncropped page turned and resized, got {turned.shape}"


@pytest.mark.sanity
@pytest.mark.parametrize(("angle", "center", "corners_found", "tilt", "aspect_ratio"), [
    (60, (400, 300), True, -30, 1 / 1.8),
    (-25, (180, 320), False, -25, 1.8)
], ids=["visible-60", "partly-visible-minus-25"])
def test_tilted_sheet_straightened(angle: float, center: tuple[int, int], corners_found: bool, tilt: float,
                                   aspect_ratio: float) -> None:
    """
    A tilted sheet is turned by the smallest angle that levels it, by its corners or, when partly off-frame, by its edges.
    """
    # A light 500 x 300 sheet on a dark table with a 160 x 80 rectangle drawn on it, both turned clockwise by the angle.
    photo = np.full((600, 800), 40, dtype=np.uint8)
    cv2.fillConvexPoly(photo, cv2.boxPoints((center, (500, 300), angle)).astype(np.int32), 220)
    cv2.polylines(photo, [cv2.boxPoints((center, (160, 80), angle)).astype(np.int32)], True, 60, 3)
    _, encoded = cv2.imencode(".png", photo)

    result = preprocess_sketch(encoded.tobytes())
    paper: dict[str, Any] = dict(result.steps[2].params)
    crop: dict[str, Any] = dict(result.steps[4].params)

    # The tilt is found from the corners when all are visible, and from the visible edges otherwise.
    assert paper["corners_found"] == corners_found, f"Expected corners_found {corners_found}, got {dict(paper)}"
    assert abs(paper["tilt_degrees"] - tilt) <= 1.5, f"Expected a tilt near {tilt}, got {paper['tilt_degrees']}"

    # The drawn rectangle comes out level, so its crop has the rectangle's proportions, turned upright at 60 degrees.
    crop_ratio = crop["width"] / crop["height"]
    assert abs(crop_ratio - aspect_ratio) < 0.15, f"Expected a crop aspect near {aspect_ratio:.2f}, got {crop_ratio:.2f}"


@pytest.mark.sanity
def test_noisy_capture() -> None:
    """
    An upside-down noisy capture yields only the upright, faint house drawing, without the hand or the tablecloth.
    """
    _, encoded = cv2.imencode(".png", np.rot90(make_noisy_scene(), 2))

    result = preprocess_sketch(encoded.tobytes(), rotation=180)
    processed = cv2.imdecode(np.frombuffer(result.payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    dark_rows, dark_columns = np.nonzero(processed < 128)

    # The 180 degree rotation is recorded as the second step.
    rotate_recorded = result.steps[1].name == "rotate" and result.steps[1].params["degrees_clockwise"] == 180
    assert rotate_recorded, f"The rotation must be recorded second, got {result.steps}"

    # The crop frames only the house, judged by its aspect ratio.
    house_aspect_ratio = 141 / 201
    aspect_ratio = result.image.width / result.image.height
    frames_only_house = abs(aspect_ratio - house_aspect_ratio) < 0.1
    assert frames_only_house, f"The crop must frame only the house, got aspect ratio {aspect_ratio:.2f}"

    # The roof is on top, so the drawing is upright.
    roof_columns = dark_columns[dark_rows == dark_rows.min()]
    floor_columns = dark_columns[dark_rows == dark_rows.max()]
    is_upright = abs(roof_columns.mean() - result.image.width / 2) < 30 and np.ptp(floor_columns) > result.image.width / 2
    assert is_upright, f"The roof must be on top, got top row columns {roof_columns.min()}-{roof_columns.max()}"

    # Few dark pixels remain, so the hand and tablecloth are gone.
    dark_share = len(dark_rows) / processed.size
    assert dark_share < 0.15, f"Only thin strokes may remain, not the hand, got {dark_share:.0%} dark pixels"


def draw_flat_sheet() -> np.ndarray:
    """
    Draw a light A4 sheet in landscape with a rectangle in the middle and a short stroke far from it in a corner.
    """
    sheet = np.full((SHEET_SIZE[1], SHEET_SIZE[0]), 215, dtype=np.uint8)
    cv2.rectangle(sheet, (250, 180), (450, 300), 50, 4)
    cv2.line(sheet, (90, 400), (150, 400), 50, 4)
    return sheet


def photograph_sheet(corners: list[tuple[int, int]]) -> bytes:
    """
    Warp the flat sheet onto the given corners of an 800 x 600 dark table photo and encode it as PNG.
    """
    width, height = SHEET_SIZE
    source = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, np.array(corners, dtype=np.float32))
    photo = cv2.warpPerspective(draw_flat_sheet(), transform, (800, 600), borderValue=40)
    return cv2.imencode(".png", photo)[1].tobytes()


def decode_stroke_mask(payload: bytes) -> np.ndarray:
    """
    Decode a black-on-white strokes PNG to a mask that is True on the strokes.
    """
    return cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) < 128


def decode_filled_mask(payload: bytes) -> np.ndarray:
    """
    Decode a canvas's filled mask PNG to a mask that is True where the canvas was filled in.
    """
    return cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) > 0


@pytest.mark.sanity
def test_paper_canvas_keeps_shifted_captures_in_one_frame() -> None:
    """
    Two photos of a skewed sheet, moved a few pixels apart, give canvases of the configured size with aligned strokes.
    """
    first = make_paper_canvas(photograph_sheet([(150, 110), (660, 80), (690, 480), (120, 500)]), 0, *CANVAS_SIZE)
    second = make_paper_canvas(photograph_sheet([(153, 107), (657, 84), (693, 477), (118, 503)]), 0, *CANVAS_SIZE)

    # Both canvases are grayscale PNGs of exactly the configured size, whatever the sheet's size in the photo.
    for canvas in (first, second):
        pixels = cv2.imdecode(np.frombuffer(canvas.payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        assert pixels.shape == (360, 512), f"Expected a 512x360 canvas, got {pixels.shape}"
        image = canvas.image
        assert (image.path, image.mode, image.width, image.height) == ("canvas.png", "L", 512, 360), f"Unexpected {image}"

    # The steps name the corner warp and the resize, without a crop, since all four corners were found.
    step_names = [step.name for step in first.steps]
    assert step_names == ["grayscale", "rotate", "isolate_paper", "fit_to_canvas"], f"Unexpected steps {step_names}"
    assert first.steps[2].params["corners_found"], f"The corners must be found, got {dict(first.steps[2].params)}"

    # Every stroke of the second capture lies within 3 px of a stroke of the first.
    first_strokes = decode_stroke_mask(extract_canvas_strokes(first.payload).payload)
    second_strokes = decode_stroke_mask(extract_canvas_strokes(second.payload).payload)
    distance_to_first = cv2.distanceTransform(np.where(first_strokes, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
    worst = float(distance_to_first[second_strokes].max())
    assert second_strokes.any() and worst <= 3, f"Strokes must land within 3 px between captures, got {worst:.1f} px"

    # The sheet warped by its corners is seen everywhere except a thin filled rim at the canvas border.
    filled = decode_filled_mask(first.filled_payload)
    inner = np.zeros_like(filled)
    inner[20:-20, 20:-20] = True
    assert not (filled & inner).any() and filled[0, 0] and filled[-1, -1], "Only a thin rim at the border may be filled"

    # Strong foreshortening in either direction must preserve the drawn rectangle's physical proportions in both orientations.
    camera_views = [[(120, 150), (680, 150), (650, 450), (150, 450)],
                    [(240, 60), (560, 70), (640, 540), (160, 530)]]
    for corners in camera_views:
        for rotation, width, height in ((0, 512, 360), (90, 360, 512)):
            corrected = make_paper_canvas(photograph_sheet(corners), rotation, width, height)
            pixels = cv2.imdecode(np.frombuffer(corrected.payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            _, _, components, _ = cv2.connectedComponentsWithStats((pixels < 128).astype(np.uint8))
            drawing = components[1:][np.argmax(components[1:, cv2.CC_STAT_AREA])]
            ratio = drawing[cv2.CC_STAT_WIDTH] / drawing[cv2.CC_STAT_HEIGHT]
            expected = 200 / 120 if rotation == 0 else 120 / 200

            # Check the recovered shape and the recorded paper ratio rather than just the canvas's outer dimensions.
            assert abs(ratio - expected) < 0.1, f"Camera angle distorted the rectangle at rotation {rotation}: {ratio:.3f}"
            paper = corrected.steps[2].params
            assert paper["corners_found"], f"All paper corners must be detected, got {dict(paper)}"
            assert paper["paper_aspect_ratio"] == width / height, f"The physical paper ratio must be recorded, got {paper}"


def photograph_cut_sheet(with_hand: bool, with_shadow: bool = False) -> bytes:
    """
    Photograph a sheet cut by the frame's right edge, optionally with a hand from that edge and a shadow on its left side.
    """
    photo = np.full((600, 800), 40, dtype=np.uint8)
    photo[80:520, 200:] = 215
    cv2.rectangle(photo, (300, 150), (500, 300), 50, 4)
    if with_hand:
        cv2.rectangle(photo, (600, 380), (800, 450), 70, -1)
    if with_shadow:
        photo[80:520, 200:260] = 100

    return cv2.imencode(".png", photo)[1].tobytes()


@pytest.mark.sanity
def test_paper_canvas_looks_for_the_sheet_only_in_the_focus_area() -> None:
    """
    A larger light board beside the sheet wins the whole frame, while a focus area on the sheet finds the sheet's corners.
    """
    sheet_corners = [(440, 160), (760, 150), (770, 410), (430, 420)]
    photo = decode_grayscale(photograph_sheet(sheet_corners))
    cv2.rectangle(photo, (30, 50), (380, 550), 215, -1)
    payload = cv2.imencode(".png", photo)[1].tobytes()
    whole = make_paper_canvas(payload, 0, *CANVAS_SIZE)
    focused = make_paper_canvas(payload, 0, *CANVAS_SIZE, focus_area=(0.5, 0.0, 0.5, 1.0))

    # Without a focus area the board is taken as the sheet, since it is the largest light region.
    whole_left = max(x for x, _ in whole.geometry.corners)
    assert whole_left < 400, f"The board left of x 400 must win the whole frame, got corners {whole.geometry.corners}"

    # The focus area's crop is recorded in frame pixels, before the paper is isolated.
    step_names = [step.name for step in focused.steps]
    assert step_names[2:4] == ["crop_to_focus_area", "isolate_paper"], f"Unexpected steps {step_names}"
    crop = dict(focused.steps[2].params)
    assert crop == {"x": 400, "y": 0, "width": 400, "height": 600, "frame_width": 800, "frame_height": 600}, f"Bad {crop}"

    # Inside the focus area the sheet's own corners are found, shifted by the crop's left edge.
    found = sorted((round(x) + 400, round(y)) for x, y in focused.geometry.corners)
    worst = max(abs(fx - sx) + abs(fy - sy) for (fx, fy), (sx, sy) in zip(found, sorted(sheet_corners)))
    assert worst <= 6, f"Expected the sheet's corners {sorted(sheet_corners)}, got {found}"


@pytest.mark.sanity
def test_paper_canvas_ignores_a_reflection_touching_the_sheet_but_not_a_hand() -> None:
    """
    Reflections touching the sheet's edge change neither its corners nor its crop, while a hand over the edge hides its corners.
    """
    sheet_corners = [(150, 110), (660, 80), (690, 480), (120, 500)]
    photo = decode_grayscale(photograph_sheet(sheet_corners))
    lit, covered = photo.copy(), photo.copy()
    cv2.circle(lit, (715, 330), 45, 255, -1)
    cv2.rectangle(lit, (660, 130), (685, 230), 215, -1)
    cv2.rectangle(covered, (560, 260), (799, 350), 60, -1)

    # The corners beside the reflections are the sheet's own, so nothing beside the sheet enters the canvas.
    found = make_paper_canvas(cv2.imencode(".png", lit)[1].tobytes(), 0, *CANVAS_SIZE).geometry.corners
    assert found is not None, "Reflections touching the sheet's edge must not hide its corners"
    worst = float(np.abs(np.array(found) - np.array(sheet_corners)).max())
    assert worst <= 8, f"Expected the sheet's corners {sheet_corners}, got {found}"

    # A sheet cut by the frame has no corners, but a reflection beside it neither tilts nor widens its crop.
    cut = decode_grayscale(photograph_cut_sheet(with_hand=False))
    plain = make_paper_canvas(cv2.imencode(".png", cut)[1].tobytes(), 0, *CANVAS_SIZE).geometry
    cv2.rectangle(cut, (60, 100), (199, 170), 215, -1)
    beside = make_paper_canvas(cv2.imencode(".png", cut)[1].tobytes(), 0, *CANVAS_SIZE).geometry
    assert beside == plain, f"The reflection must not change the crop, expected {plain}, got {beside}"

    # A hand covering part of the sheet is not paper, so the corners are left to the held sheet.
    hidden = make_paper_canvas(cv2.imencode(".png", covered)[1].tobytes(), 0, *CANVAS_SIZE).geometry.corners
    assert hidden is None, f"A hand over the sheet must hide its corners, got {hidden}"


@pytest.mark.sanity
def test_paper_canvas_without_corners_crops_to_the_paper_and_fills_a_hand() -> None:
    """
    A sheet cut by the frame is cropped to the paper's box, and a hand reaching in from the edge is filled and marked.
    """
    canvas = make_paper_canvas(photograph_cut_sheet(with_hand=True), 0, *CANVAS_SIZE)
    pixels = cv2.imdecode(np.frombuffer(canvas.payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    filled = decode_filled_mask(canvas.filled_payload)

    # The missing corners are recorded, and the crop to the paper's box comes before the resize.
    step_names = [step.name for step in canvas.steps]
    assert step_names == ["grayscale", "rotate", "isolate_paper", "crop_to_paper", "fit_to_canvas"], f"Got {step_names}"
    assert not canvas.steps[2].params["corners_found"], "The corners of a sheet cut by the frame must not be found"

    # The crop starts inside the paper, not at the table, and the canvas and its mask have the requested size.
    crop: dict[str, Any] = dict(canvas.steps[3].params)
    assert crop["x"] >= 200 and crop["y"] >= 80, f"The crop must start inside the paper, got {dict(crop)}"
    assert pixels.shape == (360, 512), f"Expected a 512x360 canvas, got {pixels.shape}"
    image = canvas.filled
    assert (image.path, image.mode, image.width, image.height) == ("canvas-filled.png", "L", 512, 360), f"Unexpected {image}"

    # The hand, at the lower right of the paper's box, is filled, while the middle of the paper is seen.
    to_canvas = (CANVAS_SIZE[0] / crop["width"], CANVAS_SIZE[1] / crop["height"])
    hand = (round((700 - crop["x"]) * to_canvas[0]), round((415 - crop["y"]) * to_canvas[1]))
    middle = (round((400 - crop["x"]) * to_canvas[0]), round((225 - crop["y"]) * to_canvas[1]))
    assert filled[hand[1], hand[0]], f"The hand at {hand} must be marked as filled"
    assert not filled[middle[1], middle[0]], f"The paper's middle at {middle} must be seen"
    assert 0.03 < filled.mean() < 0.3, f"Expected the hand and the paper's rim filled, got share {filled.mean():.3f}"


@pytest.mark.sanity
def test_paper_canvas_keeps_the_held_sheet_when_a_shadow_moves_its_detection() -> None:
    """
    A shadow on the sheet's edge moves the frame's own crop, but the held sheet gives the same canvas, still marking the shadow.
    """
    stabilizer = SheetStabilizer()
    plain = make_paper_canvas(photograph_cut_sheet(with_hand=False), 0, *CANVAS_SIZE, stabilizer=stabilizer)
    shaded_photo = photograph_cut_sheet(with_hand=True, with_shadow=True)
    held = make_paper_canvas(shaded_photo, 0, *CANVAS_SIZE, stabilizer=stabilizer)
    detected = make_paper_canvas(shaded_photo, 0, *CANVAS_SIZE)

    # On its own, the shaded frame crops the paper further right, which would shift the canvas.
    plain_crop: dict[str, Any] = dict(plain.steps[3].params)
    detected_crop: dict[str, Any] = dict(detected.steps[3].params)
    assert detected_crop["x"] > plain_crop["x"] + 20, f"The shadow must move the frame's own crop, got {detected_crop}"

    # With the stabilizer, the shaded frame reuses the first frame's sheet, and each canvas records how it got its sheet.
    sources = (plain.steps[2].params["sheet_geometry"], held.steps[2].params["sheet_geometry"])
    assert sources == ("detected", "held"), f"Expected a detected then a held sheet, got {sources}"
    assert held.geometry == plain.geometry, f"The held sheet must be the first frame's, got {held.geometry}"
    assert dict(held.steps[3].params) == plain_crop, f"The held crop must match the first, got {dict(held.steps[3].params)}"

    # The canvases are identical, since the shadow and hand are filled with the paper's own level.
    plain_pixels = cv2.imdecode(np.frombuffer(plain.payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    held_pixels = cv2.imdecode(np.frombuffer(held.payload, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    difference = int(np.abs(plain_pixels.astype(int) - held_pixels).max())
    assert difference == 0, f"The held canvas must match the first, differing by up to {difference}"

    # The shaded frame's own unseen areas, the shadow on the left and the hand from the frame edge, are still marked.
    plain_filled, held_filled = decode_filled_mask(plain.filled_payload), decode_filled_mask(held.filled_payload)
    to_canvas = (CANVAS_SIZE[0] / plain_crop["width"], CANVAS_SIZE[1] / plain_crop["height"])
    hand = (round((700 - plain_crop["x"]) * to_canvas[0]), round((415 - plain_crop["y"]) * to_canvas[1]))
    shadow = (round((245 - plain_crop["x"]) * to_canvas[0]), round((300 - plain_crop["y"]) * to_canvas[1]))
    for name, (x, y) in {"hand": hand, "shadow": shadow}.items():
        assert held_filled[y, x] and not plain_filled[y, x], f"The {name} at {(x, y)} must be marked only in the shaded frame"


def make_sheet_geometry(left: int, with_corners: bool) -> SheetGeometry:
    """
    Describe a 600 x 500 sheet at the given left edge of an 800 x 600 frame, by its corners or by its crop box.
    """
    corners = ((left, 50.0), (left + 600.0, 50.0), (left + 600.0, 550.0), (left, 550.0)) if with_corners else None
    crop = None if with_corners else (left, 50, 600, 500)
    return SheetGeometry(frame_width=800, frame_height=600, rotation=0, corners=corners, tilt_degrees=0.0, crop=crop)


@pytest.mark.sanity
def test_sheet_stabilizer_holds_a_steady_sheet_and_follows_a_lasting_move() -> None:
    """
    The stabilizer keeps its first sheet through jitter, a hidden corner, and a brief jump, and moves only for a lasting one.
    """
    stabilizer = SheetStabilizer()
    first, moved = make_sheet_geometry(100, with_corners=True), make_sheet_geometry(200, with_corners=True)

    # The first sheet is adopted, then kept through small jitter, a frame without corners, a brief jump, and the return.
    brief = [make_sheet_geometry(103, with_corners=True), make_sheet_geometry(100, with_corners=False), moved,
             make_sheet_geometry(101, with_corners=True)]
    held = [stabilizer.hold(detected) for detected in [first, *brief]]
    assert all(geometry == first for geometry in held), f"The first sheet must be kept, got {held}"

    # A move that lasts is adopted only on its last required frame.
    held = [stabilizer.hold(moved) for _ in range(SHEET_SWITCH_FRAMES)]
    expected = [first] * (SHEET_SWITCH_FRAMES - 1) + [moved]
    assert held == expected, f"Expected the move adopted after {SHEET_SWITCH_FRAMES} frames, got {held}"

    # A sheet turned on the desk with its corners out of view is adopted once the turn lasts, unlike a covered corner.
    turned = replace(make_sheet_geometry(200, with_corners=False), tilt_degrees=-30.0)
    held = [stabilizer.hold(turned) for _ in range(SHEET_SWITCH_FRAMES)]
    expected = [moved] * (SHEET_SWITCH_FRAMES - 1) + [turned]
    assert held == expected, f"Expected the turned sheet adopted after {SHEET_SWITCH_FRAMES} frames, got {held}"

    # After a reset, the next detection is adopted at once.
    stabilizer.reset()
    assert stabilizer.hold(first) == first, "A reset stabilizer must adopt the next detection"


@pytest.mark.sanity
def test_paper_canvas_without_paper_or_image() -> None:
    """
    A black frame gives a canvas of the requested size recording that no paper was found, and non-image bytes are refused.
    """
    canvas = make_paper_canvas(cv2.imencode(".png", np.zeros((480, 640), dtype=np.uint8))[1].tobytes(), 180, 512, 360)

    # The missing paper is recorded, and the size still matches.
    assert not canvas.steps[2].params["paper_found"], f"No paper must be recorded, got {dict(canvas.steps[2].params)}"
    assert (canvas.image.width, canvas.image.height) == (512, 360), f"Unexpected size {canvas.image}"

    # Bytes that are not an image raise InvalidSketchError for both the canvas and its strokes.
    with pytest.raises(InvalidSketchError):
        make_paper_canvas(b"not an image", 0, *CANVAS_SIZE)
    with pytest.raises(InvalidSketchError):
        extract_canvas_strokes(b"not an image")


@pytest.mark.sanity
def test_canvas_strokes_keep_strokes_far_from_the_drawing() -> None:
    """
    The canvas strokes keep a short stroke far from the main drawing, which the generation preprocessing drops.
    """
    photo = photograph_sheet([(150, 110), (660, 80), (690, 480), (120, 500)])
    strokes = extract_canvas_strokes(make_paper_canvas(photo, 0, *CANVAS_SIZE).payload)
    mask = decode_stroke_mask(strokes.payload)

    # The strokes image is a grayscale strokes.png of the canvas size, black on mostly white.
    image = strokes.image
    assert (image.path, image.mode, image.width, image.height) == ("strokes.png", "L", 512, 360), f"Unexpected {image}"
    assert 0 < mask.mean() < 0.1, f"Expected thin black strokes on white, got {mask.mean():.1%} dark"

    # The far stroke, near the sheet's lower left corner, survives, and the steps record it.
    far_corner = mask[int(360 * 0.7):, :int(512 * 0.3)]
    assert far_corner.any(), "The stroke far from the drawing must be kept"
    step_names = [step.name for step in strokes.steps]
    assert step_names == ["mark_strokes", "thicken_strokes"], f"Unexpected steps {step_names}"

    # The generation preprocessing drops that stroke as too far from the main drawing.
    dropped = int(preprocess_sketch(photo).steps[3].params["dropped_strokes"])
    assert dropped >= 1, f"Generation preprocessing must drop the far stroke, dropped {dropped}"


# A blank sheet's corners as photographed on a table, level and skewed.
BLANK_SHEET_CORNERS = {
    "untilted": [(100, 50), (700, 50), (700, 550), (100, 550)],
    "tilted": [(150, 110), (660, 80), (690, 480), (120, 500)],
}


def photograph_lit_sheet(corners: list[tuple[int, int]], draw_strokes: bool) -> bytes:
    """
    Photograph an A4 sheet, lit brighter on the left, on the given corners of a darker noisy table, encoded as JPEG.
    """
    width, height = SHEET_SIZE
    sheet = np.tile(np.linspace(225, 195, width), (height, 1)).astype(np.uint8)

    # Strokes in the middle, in the lower left corner, and on the dimmer right side.
    if draw_strokes:
        cv2.rectangle(sheet, (250, 180), (450, 300), 50, 4)
        cv2.line(sheet, (90, 400), (150, 400), 50, 4)
        cv2.line(sheet, (560, 120), (640, 120), 60, 4)

    # Warp the sheet onto the table, add camera noise, and compress it as a webcam would.
    source = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, np.array(corners, dtype=np.float32))
    photo = cv2.warpPerspective(sheet, transform, (800, 600), borderValue=90).astype(np.float64)
    noisy = np.clip(photo + np.random.default_rng(0).normal(0, 2, photo.shape), 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


@pytest.mark.sanity
@pytest.mark.parametrize("corners", BLANK_SHEET_CORNERS.values(), ids=BLANK_SHEET_CORNERS.keys())
def test_lit_sheet_on_a_table_marks_only_its_strokes(corners: list[tuple[int, int]]) -> None:
    """
    A blank lit sheet on a darker table has no stroke pixels, and the same sheet with strokes keeps them and no border marks.
    """
    blank_canvas = make_paper_canvas(photograph_lit_sheet(corners, draw_strokes=False), 0, *CANVAS_SIZE)
    blank_strokes = extract_canvas_strokes(blank_canvas.payload)
    blank = decode_stroke_mask(blank_strokes.payload)
    drawn_canvas = make_paper_canvas(photograph_lit_sheet(corners, draw_strokes=True), 0, *CANVAS_SIZE)
    mask = decode_stroke_mask(extract_canvas_strokes(drawn_canvas.payload).payload)

    # No pixel of the blank sheet is marked, and the whole warped sheet was used with a paper-level fill outside it.
    assert not blank.any(), f"A blank sheet must have no strokes, got {int(blank.sum())} pixels"
    assert blank_strokes.steps[0].params["kept_strokes"] == 0, f"No stroke may be kept, got {blank_strokes.steps[0].params}"
    paper = blank_canvas.steps[2].params
    filled = paper["whole_warped_sheet"] and paper["outside_fill"] == "nearest_paper"
    assert filled, f"Expected the whole warped sheet with a paper-level fill, got {dict(paper)}"

    # Each drawn stroke, including the one on the dimmer side, has marked pixels around its place on the canvas.
    scale_x, scale_y = CANVAS_SIZE[0] / SHEET_SIZE[0], CANVAS_SIZE[1] / SHEET_SIZE[1]
    stroke_boxes = {"rectangle": (250, 180, 450, 300), "far line": (90, 390, 150, 410), "dim side line": (560, 110, 640, 130)}
    for name, (left, top, right, bottom) in stroke_boxes.items():
        region = mask[round(top * scale_y):round(bottom * scale_y), round(left * scale_x):round(right * scale_x)]
        assert region.any(), f"The {name} must be kept"

    # Nothing is marked within 10 px of the canvas border, where the table or a white fill would show.
    inner = np.zeros_like(mask)
    inner[10:-10, 10:-10] = True
    border_pixels = int((mask & ~inner).sum())
    assert border_pixels == 0, f"No strokes may be marked along the border, got {border_pixels} pixels"


def photograph_full_frame_sheet(with_hand: bool) -> bytes:
    """
    Photograph a sheet that fills the whole frame with a rectangle on it, optionally with a hand and arm from the lower right.
    """
    photo = np.full((600, 800), 215, dtype=np.uint8)
    cv2.rectangle(photo, (300, 150), (500, 300), 50, 4)
    if with_hand:
        cv2.ellipse(photo, (560, 450), (70, 45), 25, 0, 360, 110, -1)
        cv2.line(photo, (560, 450), (799, 599), 110, 48)

    return cv2.imencode(".png", photo)[1].tobytes()


@pytest.mark.sanity
def test_paper_canvas_ignores_a_hand_from_the_frame_edge_when_leveling() -> None:
    """
    A hand reaching in from the frame edge is not read as the sheet's edge, so the canvas is not turned and its strokes stay put.
    """
    plain = make_paper_canvas(photograph_full_frame_sheet(with_hand=False), 0, *CANVAS_SIZE)
    with_hand = make_paper_canvas(photograph_full_frame_sheet(with_hand=True), 0, *CANVAS_SIZE)

    # The sheet's outline is measured by its convex hull, which bridges the hand, so no tilt is removed.
    paper = with_hand.steps[2].params
    assert paper["tilt_degrees"] == 0.0, f"A hand must not tilt the canvas, got {paper['tilt_degrees']} degrees"
    assert paper["tilt_outline"] == "convex_hull", f"The canvas must record how its tilt was measured, got {dict(paper)}"

    # Every stroke of the capture with the hand lies within 3 px of a stroke of the capture without it.
    plain_strokes = decode_stroke_mask(extract_canvas_strokes(plain.payload).payload)
    hand_strokes = decode_stroke_mask(extract_canvas_strokes(with_hand.payload).payload)
    distance_to_plain = cv2.distanceTransform(np.where(plain_strokes, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
    worst = float(distance_to_plain[hand_strokes].max())
    assert hand_strokes.any() and worst <= 3, f"Strokes must stay within 3 px with a hand in the frame, got {worst:.1f} px"

    # Generation preprocessing keeps its own leveling, which records no tilt outline, so generation sketches stay unchanged.
    generation_paper = preprocess_sketch(photograph_full_frame_sheet(with_hand=True)).steps[2].params
    assert "tilt_outline" not in generation_paper, f"Unexpected tilt outline in {dict(generation_paper)}"


@pytest.mark.sanity
def test_order_corners_handles_strong_foreshortening_and_tiny_contours() -> None:
    """
    Strongly foreshortened, asymmetric, and steeply tilted quads stay convex and preserve warped marks, while tiny or
    invalid contours fall back cleanly.
    """
    from sketchloop.preprocessing import (find_paper_corners, fit_sheet_sides, is_valid_corner_quad, order_corners,
                                          warp_by_corners)

    # Symmetric trapezoid keeps exact clockwise order regardless of CW or CCW input ordering.
    quad = np.array([[220, 140], [420, 140], [560, 260], [80, 260]], dtype=np.float32)
    expected = [[220.0, 140.0], [420.0, 140.0], [560.0, 260.0], [80.0, 260.0]]
    for variant in (quad, quad[::-1], np.roll(quad, 2, axis=0)):
        ordered, _ = order_corners(variant)
        assert ordered.tolist() == expected, f"Expected four distinct clockwise corners, got {ordered.tolist()}"
        assert is_valid_corner_quad(ordered), f"Ordered trapezoid must be convex, got {ordered.tolist()}"

    # Asymmetric foreshortened convex sheet detected from a real frame stays convex and warps a corner mark cleanly.
    frame = np.full((480, 640), 40, dtype=np.uint8)
    asymmetric = np.array([[57, 128], [474, 38], [584, 201], [599, 417]], dtype=np.int32)
    cv2.fillConvexPoly(frame, asymmetric, 240)
    mark_center = tuple(np.round(0.75 * asymmetric[0] + 0.25 * asymmetric.mean(axis=0)).astype(int))
    cv2.circle(frame, mark_center, 6, 30, -1)
    detected = find_paper_corners(frame)
    assert detected is not None, "The synthetic asymmetric sheet must have four detected corners"
    ordered_asym, tilt_asym = order_corners(detected)
    assert is_valid_corner_quad(ordered_asym), f"Asymmetric sheet corners crossed or collapsed: {ordered_asym.tolist()}"
    warped, transform, _ = warp_by_corners(frame, ordered_asym, tilt_asym)
    expected_mark = cv2.perspectiveTransform(np.array([[mark_center]], dtype=np.float32), transform)[0, 0]
    ys, xs = np.where(warped < 100)
    assert xs.size > 0, "Expected the known ink mark to survive perspective warping"
    actual_mark = np.array([float(xs.mean()), float(ys.mean())])
    error = float(np.linalg.norm(actual_mark - expected_mark))
    assert error <= 3.0, f"Expected warped mark near {expected_mark.tolist()}, got {actual_mark.tolist()} ({error:.1f} px)"

    # Steeply rotated rectangles stay convex with four distinct corners, and collapsed/non-convex quads are rejected.
    center = np.array([300.0, 220.0])
    base = np.array([[-120.0, -70.0], [120.0, -70.0], [120.0, 70.0], [-120.0, 70.0]])
    for angle in (-35.0, 35.0):
        rad = np.radians(angle)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        rotated_quad = (base @ rot.T + center).astype(np.float32)
        ordered_rot, _ = order_corners(rotated_quad)
        assert is_valid_corner_quad(ordered_rot), f"Rotated quad at {angle} deg must remain valid"

    crossed = np.array([[0, 0], [100, 100], [100, 0], [0, 100]], dtype=np.float32)
    assert not is_valid_corner_quad(crossed), "A crossed bow-tie quad must be rejected"
    tiny = np.array([[[10, 10]], [[11, 10]], [[11, 11]]], dtype=np.int32)
    assert fit_sheet_sides(tiny, tolerance=10.0) == [], "A tiny collapsed contour must return no sides"


def erode_to_skeleton(mask: np.ndarray) -> np.ndarray:
    """
    Compute the plain erosion skeleton without the full-image guard, as a reference for masks it already handled.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    remaining, skeleton = mask.copy(), np.zeros_like(mask)
    while cv2.countNonZero(remaining):
        eroded = cv2.erode(remaining, kernel)
        skeleton |= cv2.subtract(remaining, cv2.dilate(eroded, kernel))
        remaining = eroded

    return skeleton


@pytest.mark.sanity
def test_skeleton_of_a_mask_filling_the_whole_image_ends_with_a_line_inside_it() -> None:
    """
    A mask filling the whole image, such as a lasso over the whole canvas, is thinned within a deadline instead of hanging.
    """
    mask = np.full((64, 48), 255, dtype=np.uint8)
    results: list[np.ndarray] = []
    worker = threading.Thread(target=lambda: results.append(find_skeleton(mask)), daemon=True)
    worker.start()
    worker.join(timeout=5)

    # The thinning finished and left a line, all of it inside the image.
    assert results, "Thinning a mask that fills the whole image did not finish within 5 s"
    skeleton = results[0]
    assert skeleton.shape == mask.shape, f"Expected the skeleton in the mask's shape, got {skeleton.shape}"
    assert 0 < cv2.countNonZero(skeleton) < mask.size // 4, f"Expected a thin line, got {cv2.countNonZero(skeleton)} pixels"


@pytest.mark.sanity
@pytest.mark.parametrize("filled_rows", [slice(0, 0), slice(30, 31), slice(0, 10), slice(20, 40)])
def test_skeleton_of_other_masks_is_unchanged_by_the_full_image_guard(filled_rows: slice) -> None:
    """
    Empty, one-pixel-wide, edge-touching, and inner masks keep the skeleton plain erosion gave them.
    """
    mask = np.zeros((64, 48), dtype=np.uint8)
    mask[filled_rows, 5:40] = 255

    # The guard only takes over when erosion makes no progress, so these skeletons stay byte-identical.
    assert np.array_equal(find_skeleton(mask), erode_to_skeleton(mask)), f"Skeleton changed for rows {filled_rows}"
