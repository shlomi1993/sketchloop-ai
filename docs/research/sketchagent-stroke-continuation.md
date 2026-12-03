# SketchAgent-style stroke continuation

Checked 2026-11-29. The owner did not approve the API trial and ruled out sending sketches to API models, so no API call was made. The trial ran locally with Ollama instead, as [the local trial](#local-qwen3-vl-trial) records, and its script has no API path. The API guidance below is kept as the source review that preceded that decision.

## Question and decision informed

Raster editors redrew whole objects instead of adding a local part (see the [Klein trial](klein-continuation-trial.md), especially its region-steered follow-up). The owner approved testing a vision-language model that returns stroke coordinates instead of pixels, modeled on SketchAgent. This note answers five questions for that trial:

1. How does SketchAgent represent the canvas?
2. What exact stroke syntax does the model emit, and how do points become curves?
3. How are existing strokes given to the model in collaborative sketching and in editing, and how is the model kept to a few strokes?
4. Which model and settings were used, at what latency and cost, and with which failures?
5. What license covers the code and prompts?

It informs the design of one isolated trial script in `scripts/` that sends a 512x360 grayscale sketch, the Initial and Guidance prompts, and an optional marked region to the Claude Messages API, then renders the returned strokes as an overlay. The project's sketches exist only as raster images, so the note also covers how to adapt a method whose collaborative mode relies on known stroke coordinates.

[Next-stroke suggestions](next-stroke-suggestions.md) previously excluded SketchAgent because it needs a cloud API. That constraint still matters for the study, as discussed under open questions.

## Sources

| Source | Version or scope read | Date read |
| --- | --- | --- |
| Vinker, Rott Shaham, Zheng, Zhao, Fan, and Torralba, *SketchAgent: Language-driven sequential sketch generation*, [arXiv:2411.17673](https://arxiv.org/abs/2411.17673) | v1 HTML, submitted 2024-11-26, license CC BY-NC-SA 4.0. Main text, appendix B.4, user study, and backbone comparison | 2026-11-29 |
| Same paper, CVPR 2025, pp. 23355-23368, [CVF open access](https://openaccess.thecvf.com/content/CVPR2025/html/Vinker_SketchAgent_Language-Driven_Sequential_Sketch_Generation_CVPR_2025_paper.html), DOI 10.1109/CVPR52734.2025.02175 | Page numbers and DOI from search results and the mlanthology record. The CVF page returned HTTP 403, so the camera-ready text was not compared with arXiv v1 | 2026-11-29 |
| [SketchAgent code repository](https://github.com/yael-vinker/SketchAgent) | Commit `14c4043064e91a0b2823718e4831b727e3c506d7` (2025-05-28), the default branch head. Read in full: `prompts.py`, `utils.py`, `gen_sketch.py`, `collab_sketch.py`, `chat_interface.py`, `chat_and_edit.py`, `README.md`, `LICENSE`, and the environment files | 2026-11-29 |
| Claude API docs: [models overview](https://platform.claude.com/docs/en/about-claude/models/overview), [model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations), [Claude Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/overview), [vision](https://platform.claude.com/docs/en/build-with-claude/vision), [coordinates and bounding boxes](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates), [effort](https://platform.claude.com/docs/en/build-with-claude/effort), [structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs), [errors](https://platform.claude.com/docs/en/api/errors), and [API version 2026-10-21 migration](https://platform.claude.com/docs/en/api/migration-2026-10-21) | Live pages | 2026-11-29 |
| [anthropic on PyPI](https://pypi.org/project/anthropic/2.14.0/) | 2.14.0, uploaded 2026-11-24, Apache-2.0, Python >=3.10, OS independent | 2026-11-29 |

## Findings

Labels: **verified (code)** means read in the pinned repository, **verified (paper)** means read in arXiv v1, **verified (docs)** means read in current Claude documentation, and **inference** is this note's reasoning.

### 1. Canvas representation

- **Verified (code):** `utils.create_grid_image(res=50, cell_size=12)` builds a white RGB image of `(res + 1) * cell_size` = 612x612 px. A one-cell label column on the left holds row numbers 1 to 50, with 50 at the top, and a one-cell label row at the bottom holds column numbers 1 to 50. The drawable area is 600x600 px. Only the label strips have borders. No interior grid lines are drawn.
- **Verified (code):** cells are named `x{column}y{row}`. The center of cell `xNyM` is at pixel `(12N + 6, 606 - 12M)`, so `x1y1` is the bottom-left cell at (18, 594) and `x50y50` is the top-right cell at (606, 6). The origin is bottom-left with y increasing upward, the opposite of image convention.
- **Verified (code):** the system prompt states the same convention: "the bottom-left cell is 'x1y1', the cell to its right is 'x2y1'". Both axes run 1 to `{res}`.
- **Verified (code):** in text-to-sketch generation and in collaborative mode, the canvas image is never sent. Every call sets `init_canvas_str = None`, with a comment saying "in case we don't want to insert the empty canvas to the model". The grid exists for the model only as the text description in the system prompt.
- **Verified (paper):** the paper says the agent receives "(3) a blank canvas on which the agent can draw" and defines "the canvas as a numbered grid". It does not say how the canvas is attached. **Contradiction recorded:** the released code sends no canvas image outside chat editing.
- **Verified (code):** in chat editing, the rendered sketch is sent as a base64 JPEG on a plain white background without grid labels. `save_sketch` is commented "Save the result with clean white background (no grid)".

### 2. Stroke output format and rendering

- **Verified (code):** the user prompt asks for reasoning in `<thinking>` tags and the answer in `<answer>` tags, containing `<concept>` and `<strokes>`. Each stroke is a numbered tag. The house example in `prompts.py` shows the exact syntax:

  ```xml
  <strokes>
      <s1>
          <points>'x13y27', 'x24y27', 'x24y27', 'x24y11', 'x24y11', 'x13y11', 'x13y11', 'x13y27'</points>
          <t_values>0.00,0.3,0.25,0.5,0.5,0.75,0.75,1.00</t_values>
          <id>house base front rectangle</id>
      </s1>
  </strokes>
  ```

  Points are single-quoted cell names separated by commas. `t_values` are bare decimals, one per point, from 0 to 1. `id` is a short part label.
- **Verified (code):** generation uses the stop sequence `</answer>` and appends it afterwards. `parse_xml_string` takes only the first `<strokes>...</strokes>` block, parses it with `xml.etree.ElementTree`, builds a Python list literal, clamps every integer to `[1, res]` with a regex, and evaluates it with `ast.literal_eval`. Out-of-range cells are silently clamped.
- **Verified (code):** each cell becomes its center pixel. `estimate_bezier_control_points` treats the points as samples on a curve at the given t-values, not as control points. One point gives a dot, two give a line, three give a least-squares quadratic Bezier, and four or more give a least-squares cubic Bezier. If the counts of points and t-values differ, t-values are replaced by evenly spaced values. With more than four points, if the mean fitting error exceeds 5 px and there are at least seven points, the stroke splits at its middle point into two cubic segments, with t renormalized and the joint shared. A stroke therefore renders as at most two Bezier segments.
- **Verified (code):** the corner idiom repeats the corner point with adjacent, non-monotonic t-values, for example `'x13y27', 'x18y37', 'x18y37', 'x24y27'` with `0.00,0.55,0.5,1.00`. The least-squares fit absorbs this, so corners come out rounded rather than sharp. The prompt also asks for "at least two intermediate points" per stroke.
- **Verified (code):** strokes become SVG paths (`M` with `L`, `Q`, or `C`), black, round line caps, and `stroke-width` 7.0 px on the 612 px canvas in `gen_sketch.py` and chat editing, or `cell_size * 0.6` = 7.2 px in `collab_sketch.py`. CairoSVG rasterizes them.
- **Verified (paper):** "we treat the specified (x,y) coordinates as a set of desired points sampled along the curve" and "we fit a cubic Bézier curve to the sampled points by solving a system of linear equations using least squares", with a recursive split for large error. The paper does not state the stroke width.

### 3. Prompts and how existing strokes reach the model

- **Verified (code), system prompt:** casts the model as "an expert artist", describes the grid, defines a stroke as start, end, and at least two intermediate cells with a t-value for each, then gives worked examples for curves, an ellipse, a circle, corners, a triangle, rectangles, a dot, and a straight line. It ends by asking the model to begin with the most important part and refine step by step. It also states that the points "define a smooth stroke that follows a Bezier curve".
- **Verified (code), user prompt `sketch_first_prompt`:** opens with "I provide you with a blank grid", inserts the house example as `<examples>`, asks the model to plan parts and sketching order in `<thinking>`, and then defines the output fields. The house example shows the same house growing over four stages, from front and roof to the right side, then windows and a door.
- **Verified (code), collaborative mode in `collab_sketch.py`:**
  1. At session start, one call with stop sequence `<strokes>` produces only the `<thinking>` plan from the concept. The running history becomes that plan followed by `<strokes>`.
  2. A user's browser stroke, given as points with timestamps, becomes cell names. A point is kept when it lies within 5 px of a cell center, or 8 px if no point qualifies, and consecutive duplicates are dropped. Timestamps are normalized to t-values. The stroke is appended as `<sN><points>...</points><t_values>...</t_values>` with no `<id>`. In collaborative mode its closing tag is not appended either, so the model's continuation first completes the user's stroke, naming it, before adding its own.
  3. For the agent's turn, the whole history is sent as an **assistant prefill** after the same user prompt, with stop sequence `</s{N}>` for the agent's next stroke number and no image. The returned stroke is extracted by its tag. Output containing `</strokes>` or `</answer>` is treated as "Agent decided that the sketch is finished!".
  So existing strokes reach the model only as coordinates, and the limit of one stroke per turn is enforced by the stop sequence, not by instruction.
- **Verified (paper):** "The user-drawn strokes are processed and converted into the agent's format by reversing our fitting process", "selecting the points closest to each cell's center on the grid", and the converted strokes are "chained with the agent's sequence, after which the agent resumes sketching until the next stopping token".
- **Verified (paper), chat editing prompt in appendix B.4:** the edit instruction, such as adding glasses to a cat, is followed by a request to describe the location of the added concepts in thinking tags and the phrases "Only provide the added strokes" and "Respond in the same format as before". The paper says editing works by "feeding the rendered canvas back to the agent", with input that "combines both text and images".
- **Verified (code), chat editing in `chat_interface.edit_sketch_in_chat_add`:** the request repeats the original user prompt and the model's earlier answer with all its strokes, then adds a user turn with the rendered sketch image and "Please add {add_object} to the existing sketch of {object_to_edit}." New strokes from the first `<strokes>` block are appended to the existing list. Editing therefore gives the model both coordinates, through the earlier answer, and an image. **Contradiction recorded:** the released edit prompt is shorter than the B.4 prompt and lacks "Only provide the added strokes".

### 4. Model, settings, latency, cost, and failures

- **Verified (code and paper):** every script defaults to `claude-3-5-sonnet-20240620`, with `max_tokens` 3000. The "deterministic" mode sets `temperature` 0 and `top_k` 1 and is the default in `gen_sketch.py` and chat editing. Collaborative mode is "stochastic" and sends no sampling parameters. The paper used default settings, and temperature 0 with top_k 1 for controlled experiments.
- **Verified (paper):** "approximately 20 seconds" per complete sketch, "about 8 seconds" per stroke in collaborative mode, and "an average cost of $0.05 per sketch" through the official API. These figures are for Claude 3.5 Sonnet in 2024.
- **Verified (paper), backbones:** CLIP zero-shot Top-1 and Top-5 on 500 sketches of 50 classes were 0.23 and 0.44 for Claude 3.5 Sonnet, 0.15 and 0.30 for GPT-4o, and 0.13 and 0.27 for Claude 3 Opus. Llama-3.1-405B reached 0.052 Top-1, and Llama-3.2-11B-Vision "frequently replicates the in-context example of a house". Removing the chain of thought lowered Top-1 from 0.23 to 0.14, and a more detailed in-context example made outputs copy it, with Top-1 0.07. These are recognizability signals, not measures of design quality.
- **Verified (paper), editing:** 54 edited sketches followed the instruction 92% of the time, 94% for stated spatial relations and 88% for inferred ones. All edits were additions. The evaluation procedure was not found in the sections read.
- **Verified (paper), failures:** complex concepts become abstract, human figures look simple, letters and numbers are hard, and classes are confused, for example car with truck or turtle. In 14 of 240 collaborative sketches, the person and the agent misread each other's strokes, sometimes duplicating a part such as a second head. The paper notes that multimodal models "often struggle with spatial reasoning tasks". Collaborative full sketches reached 0.75 CLIP recognition, against 0.10 for agent-only and 0.13 for user-only strokes.
- **Inference:** the duplicate-part failure is the stroke-level analog of the whole-object redraws seen with raster editors. The trial should measure it directly.

### 5. License

- **Verified (code):** `LICENSE` is MIT, "Copyright (c) 2024 yael-vinker". The prompts live in `prompts.py`, so the MIT license covers them.
- **Verified (code):** the README badge says Apache. **Contradiction recorded.** Inference: the `LICENSE` file is the operative grant. If the trial script embeds adapted prompt text from `prompts.py`, include the MIT copyright and permission notice beside it.
- **Verified (paper):** arXiv v1 is CC BY-NC-SA 4.0. Do not copy prompt figures or other paper text into the repository. Write instructions inspired by appendix B.4 in our own words.

### 6. Current Claude API constraints that change the method

- **Verified (docs):** `claude-3-5-sonnet-20240620` was retired on 2025-10-28, with `claude-sonnet-5-5` as the recommended replacement. The paper's backbone cannot be rerun.
- **Verified (docs):** "Claude 4.6 and later models ... do not support prefilling assistant messages", returning a 400 error. The collaborative prefill mechanism cannot be used as written, and every request must end with a user message.
- **Verified (docs):** API version `2026-10-21` removes `temperature`, `top_p`, and `top_k`. Sending any of them returns a 400 error, even at the default value, and earlier API versions already reject non-default values on Claude 4.7 and later. The paper's deterministic mode is unavailable. There is no seed, so repeated calls differ.
- **Verified (docs), images:** cost is `ceil(width / 28) * ceil(height / 28)` visual tokens. Standard-tier models allow a 1,568 px long edge and 1,568 tokens. Claude 4.7 and later allow 2,576 px and 4,784 tokens. A 512x360 image costs 247 tokens and is never resized. Setting `"transformations": {"oversized_image": "error"}` on an image block turns any silent resize into an error.
- **Verified (docs), coordinates:** "Claude works best with absolute pixel coordinates", the origin is the top-left corner with y increasing downward, and Claude "does not work well when you ask for normalized coordinates". Coordinate outputs are described as approximate.
- **Verified (docs), thinking and effort:** `output_config.effort` takes `low`, `medium`, `high`, `xhigh`, or `max`. Claude Sonnet 5.5 defaults to `high`, and `thinking: {"type": "between_tools"}` skips up-front thinking at `high` or below. Claude Opus 5.5 always thinks and defaults to `medium`. Thinking counts toward `max_tokens`, and responses can contain thinking blocks before the text block.
- **Verified (docs), structured outputs:** `output_config.format` accepts a JSON schema, but numeric bounds are unsupported and `minItems` accepts only 0 or 1, so stroke counts and coordinate ranges must be checked locally.
- **Verified (docs), prices per million tokens:** Claude Sonnet 5.5 costs $2 input and $10 output, Claude Opus 5.5 $4 and $20, and Claude Haiku 5.5 from $0.10 and $0.50. Sonnet 5.5 retires not sooner than 2027-09-28.
- **Verified (PyPI and local environment):** `anthropic` 2.14.0 needs Python >=3.10, supports Windows, macOS, and Linux, and depends on `httpx2`, `pydantic`, `jiter`, `anyio`, and others. It is not installed in the project environment. `httpx` 0.28.1 is installed there as an existing transitive dependency.

## Options compared

How to give a raster-only sketch to a stroke-emitting model:

| Option | Fidelity to SketchAgent | Extra work | Coordinates | Main risk |
| --- | --- | --- | --- | --- |
| A. Image plus grid language | Like chat editing without the earlier answer | Label strips on the image | SketchAgent cells, bottom-left origin | The model cannot read exact positions of existing ink from pixels alone |
| B. Image plus traced strokes as cells | Closest to the collaborative conversion and the editing history | Thinning and tracing, then cell conversion and arc-length t-values. OpenCV thinning lives in the contrib build, and scikit-image is not installed | SketchAgent cells | Tracing errors, double outlines from contours, and no drawing order |
| C. Image plus pixel coordinates | Keeps the stroke format, changes the coordinate language | None | Pixels, top-left origin, as current docs recommend | Departs from the paper's tested language |
| D. Literal collaborative replay with prefill | Exact | None | Cells | Impossible on current models, which reject prefill |

For A and C, a cheap middle ground is to add a text summary of existing ink: the bounding box and extreme points of each connected ink component, in the arm's own coordinates. This anchors placement without full tracing. Inference only.

## Recommendation and confidence

Run one bounded trial comparing two arms that differ only in coordinate language:

- **Arm G, grid:** SketchAgent's language adapted to the canvas. Use 64 by 45 cells of 8 canvas pixels, which tile 512x360 exactly. Show the sketch at twice the size with SketchAgent-style label strips, giving a 1040x736 image of 1,026 visual tokens.
- **Arm P, pixels:** the same stroke tags, but each point is `(x, y)` in pixels of a 1024x720 image with top-left origin, as current docs recommend. That image costs 962 visual tokens.

Both arms get the same text: Initial prompt, Guidance prompt, a summary of existing ink, the region as an outlined box in the image and as coordinates in the text, and an instruction to add only new strokes. Defer option B unless both arms place strokes poorly relative to existing ink.

Use `claude-sonnet-5-5` with effort `medium` and adaptive thinking, which keeps the reasoning step the paper found important. Make 3 repeated calls per case and arm, since no seed exists. With the car, chair, and airplane synthetic cases plus the camera curve, that gives 24 calls, matching the earlier trials.

Confidence is high for the verified format and prompt details. Confidence is low that either arm will give useful local continuations. The paper never tested continuation from a raster-only sketch, its collaborative mode relied on exact coordinates, and it reports duplicated parts. The trial is still cheap and informative because it removes the preservation problem by construction: the overlay can only add strokes.

## Implementation guidance

### Target

A new isolated script, for example `scripts/compare_sketchagent_continuations.py`, beside the Klein scripts. It reuses `build_cases`, `save_image`, `REGIONS`, and `measure_region_edit` from the existing comparison scripts. No change to `src/`, no new application dependency, and no component registration until a decision follows.

### Transport and versions

- **Preferred for the trial:** call `POST https://api.anthropic.com/v1/messages` with the installed `httpx` 0.28.1 and headers `x-api-key`, `anthropic-version: 2026-10-21`, and `content-type: application/json`. This installs nothing. Import `httpx` inside the calling function so other scripts can import the module offline.
- **If the trial graduates:** use `anthropic==2.14.0` in a separate environment first, like the Klein environment, and record a constraints file. Adding it to the application is a dependency decision that needs an ADR.
- Read the key from `ANTHROPIC_API_KEY` in the environment only. Never write it to the manifest, logs, or repository.
- Default to a dry run that writes the model image and request JSON without network access. Require an explicit flag such as `--call-api` and a call cap for paid calls.

### Minimal outline

```python
# Arm G: canvas pixel to SketchAgent cell, 8 px cells, bottom-left origin.
def cell_center(column: int, row: int) -> tuple[float, float]:
    return 8 * column - 4, 360 - (8 * row - 4)


request = {
    "model": "claude-sonnet-5-5",
    "max_tokens": 8000,
    "system": system_text,  # Adapted SketchAgent system prompt with grid size and origin
    "output_config": {"effort": "medium"},
    "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_base64},
         "transformations": {"oversized_image": "error"}},
        {"type": "text", "text": user_text},
    ]}],
}
# No temperature, top_p, top_k, or assistant prefill. Read only blocks whose type is "text".
```

The user text should contain, in order:

1. The Initial prompt and Guidance prompt, labeled as the person's own words.
2. A statement that the image is the person's unfinished drawing and that every dark line already exists.
3. The existing-ink summary in the arm's coordinates.
4. The region, if any, as an outlined box in a color absent from the sketch, such as blue, plus its bounds in the arm's coordinates.
5. The rules: add at most four new strokes, do not redraw or trace existing lines, and keep new strokes inside the region when one is given.
6. A request to describe where the added strokes go in `<thinking>`, then answer in `<answer><strokes>...</strokes></answer>` with numbered `<sN>` tags.

Adapt the house example into an addition example. Show strokes s1 to s4 as the existing house and only s5 to s7, the windows and door, as the answer. This turns SketchAgent's own staged example into a demonstration of adding without redrawing. Keep the MIT notice with the adapted text. Avoid examples from the study's design tasks.

### Parsing and rendering

- Parse only inside the first `<answer>`, then the first `<strokes>` block. Use a tolerant regex per stroke rather than strict XML, because thinking text can contain stray tags. Accept cell names `x(\d+)y(\d+)` for arm G and `\((\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\)` pairs for arm P.
- Port SketchAgent's least-squares Bezier fit, including the 5 px mean-error split and the evenly spaced fallback for mismatched t-values, rather than importing the repository. That repository is not a package, imports `cairosvg` and `anthropic` at module level, and pins Python 3.8.
- Render with `cv2.polylines` on curves sampled at about 100 points, in a suggestion color, 3 canvas pixels wide to match the sketch lines. This avoids CairoSVG, which needs the native Cairo library and is awkward on Windows. Also save an SVG of the fitted paths for inspection.
- Keep strokes as raw and region-filtered sets. A stroke is kept when at least 80% of its sampled points fall inside the region grown by 8 canvas pixels.

### Gate, fixed before the run

Reuse `measure_region_edit` on the original canvas composited with the rendered strokes, with the same thresholds as the region trial. Preservation is 1.0 by construction, so report it but do not count it as evidence. Add three metrics:

- **Retrace share:** the fraction of suggested-stroke pixels within 4 px of existing ink. A high value means the model redrew the object. Treat a share above 0.2 as failing.
- **Parse health:** strokes parsed, strokes with mismatched t-values, clamped or out-of-range points, and calls with no strokes.
- **Stroke count:** raw and kept.

An arm passes a case when two of three calls pass and a visual review finds the part plausible.

### Parameters to record

For each call, record:

- Model ID, `anthropic-version`, transport and version, effort, thinking setting, and `max_tokens`.
- The full system and user text with SHA-256 hashes, plus the image file, its SHA-256, and its dimensions.
- The arm, grid size, cell size, scale factor, origin, and region in canvas and arm coordinates.
- The response `id`, returned `model`, `stop_reason`, `usage` including input, output, and thinking tokens, the `request-id` header, wall time, and the full raw response JSON.
- Parsed points, t-values, fitted control points, render settings, filter results, and gate measurements.

Exact replay is impossible. Sampling runs at temperature 1.0 with no seed, the server can change outside the pinned model ID, and the model will retire, not sooner than 2027-09-28 for Sonnet 5.5. Record that responses are retained artifacts, not reproducible outputs.

### Pitfalls

- The grid's y axis points up and the pixel arm's points down. A mixed-up convention shows as vertically mirrored strokes. Check it with a canned `x1y1` dot before any paid call.
- Do not reject non-monotonic t-values, because the corner idiom uses them.
- SketchAgent's `response.content[0].text` breaks when a thinking block comes first. Select text blocks by type.
- Send PNG, not SketchAgent's JPEG, so thin lines are not blurred, and keep `oversized_image` set to `error`.
- The region trial found a pale tint ignored. Use an outline plus coordinates, and never fill the region.
- Count cost from `usage`. Rough estimate by inference: 4,000 to 6,000 input tokens and 1,000 to 4,000 output tokens per call, about $0.02 to $0.05 on Sonnet 5.5, so about $1 for 24 calls.
- The house example may pull outputs toward complete objects, as Llama did in the paper. Inspect for whole-object drawings.

### Test ideas and fake backend

- Keep the request builder, parser, Bezier fit, renderer, and metrics as pure functions. The network call should be one small function that takes a transport.
- Add `--response-file PATH` to parse a canned response instead of calling the API. Canned responses should cover a dot, a line, a quadratic, a cubic, a split stroke, the corner idiom, an out-of-range cell, a missing `t_values`, a stroke inside `<thinking>`, and a response with no strokes.
- If the script graduates to a component, test the transport with `httpx.MockTransport`, assert that requests never contain `temperature`, `top_k`, or a trailing assistant message, and keep model calls behind the existing explicitly invoked model marker. Default checks then stay offline.

## Local Qwen3-VL trial

The owner did not approve the API trial, so the same protocol ran locally on the M2 Pro with Ollama 0.40.19 and `qwen3-vl:8b`, a 6.2 GB Q4_K_M model with thinking on by default. Seeds 7, 19, and 42 served as repeats, with a 16,384-token context. The script, `compare_stroke_continuations.py`, is kept locally in the ignored `data/trial-scripts/` folder, and it reuses the cases, regions, and gate of the [Klein region follow-up](klein-continuation-trial.md#region-steered-follow-up). The gate adds a retrace share of at most 0.2. Run it from that folder with `--call-model --output <new folder> --camera-sketch <strokes PNG>`. Outputs, raw responses, thinking text, and overlays stay in ignored storage under `data/continuation-prototype/strokes-ollama-01/`.

All 24 calls completed and stopped normally. Every response parsed with no clamped points or mismatched t-values. No call changed the existing sketch, because strokes are only added. Each call took 110 to 589 s, median 360 s, while the model generated 3,039 to 14,003 tokens, median 9,135, mostly thinking.

| Case | Grid arm | Pixel arm | Visual review |
| --- | --- | --- | --- |
| Car, two wheels | 0 of 3 | 0 of 3 | Small arcs pressed against the body line, not readable as wheels, and the retrace share failed in five calls |
| Chair, legs | 3 of 3 | 3 of 3 | Two straight legs under the seat corners in every call |
| Airplane, wing | 0 of 3 | 0 of 3 | Traced the blue region outline instead of drawing a wing |
| Camera curve, wheel | 1 of 3 | 0 of 3 | One circle across the arch passed, while the rest were small hooks or arcs |

Decision: neither arm passes the 2-of-3 rule beyond the chair, which raster editing also handled. The model treats the region outline as content to trace, and wheels come out as fragments. At about six minutes per call the local model is unusable in the study whatever its quality. The stroke format itself behaved well: parsing was reliable and the sketch was never replaced. A stronger model may still place useful strokes, but testing one needs the API approval this trial avoided.

## Open questions for the owner

Questions 1 to 3 are resolved: the owner ruled out API models, and the trial ran locally.

1. Sending sketches to Anthropic moves data off the machine. The trial uses synthetic sketches. Do you approve uploading the camera-curve capture, which came from your own webcam? Any study use would send participant drawings and prompts, which conflicts with S05 local storage unless participants consent and an ADR records it.
2. The trial needs your API key in the environment and authorization for paid calls. Is a cap of 24 calls and about $2 acceptable?
3. Should Claude Opus 5.5 be added as a third arm if Sonnet 5.5 places strokes poorly? It doubles the token price.
4. What suggestion latency is acceptable in the study? The paper reported about 8 s per stroke in 2024 with a different model, and current latency is unmeasured.
5. If neither arm works, should the next step be option B with stroke tracing, or a stop to the stroke-output approach?
