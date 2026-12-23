"""
The show subcommand, which prints a saved session's records and lists missing or changed files.
"""

import argparse

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from rich.console import Console
from rich.table import Table
from typing import Final

from sketchloop.cli.common import describe_selection, format_machine, format_timings
from sketchloop.domain import Unavailable
from sketchloop.experiments import (SESSION_FILE, BenchmarkSummary, CandidateEventKind, DrawingEnd, DrawingRecord,
                                    ExperimentRecordError, PromptOrigin, PromptSuggestionRecord, RerunComparison, RevealRecord,
                                    RevealRequest, RoundRecord, SavedSession, StudyCondition, SuggestionRecord, SuggestionStage,
                                    compare_rounds, decide_reveal, decide_suggestion, format_value, load_session,
                                    summarize_benchmark)
from sketchloop.follow import PROVISIONAL_RULE, FollowDecision, FollowResult, FollowRule


REPLAY_LIMITS: Final = "A rerun restores the recorded conditions. Equal seeds do not guarantee identical images across devices, library versions, or model revisions."  # noqa: E501
OLDER_TIMINGS_NOTE: Final = "Recorded by an older sketchloop: generation may include the model load, and capture, saving, and total were not measured."  # noqa: E501
P95_RELIABLE_ROUNDS: Final = 20
COMPUTED_NOTE: Final = "computed by show, not recorded"
END_PHRASES: Final = {
    DrawingEnd.FINISHED: "finished",
    DrawingEnd.NEW_SESSION: "ended by a new session",
    DrawingEnd.RESTARTED: "restarted by a new orientation or focus area",
}
FAKE_SUGGESTER_WARNING: Final = "FAKE SUGGESTER: these parts are test shapes, not suggestions from a real model."
FAKE_CANDIDATES_WARNING: Final = "FAKE CANDIDATES: these pieces are test shapes, not output from a real model."
CANDIDATES_NOT_RECORDED: Final = "Candidates, lassos, and reveals: not recorded"
CONDITION_WORDS: Final[dict[str, str]] = {StudyCondition.AI: "with AI", StudyCondition.NO_AI: "without AI"}


def format_controls(controls: Mapping[str, object]) -> str:
    """
    Format controls as name=value pairs on one line, or "none".
    """
    return ", ".join(f"{name}={format_value(value)}" for name, value in controls.items()) or "none"


def format_seconds(seconds: float | Unavailable) -> str:
    """
    Format a duration such as "3.21 s", or why it is unavailable.
    """
    return format_value(seconds) if isinstance(seconds, Unavailable) else f"{seconds:.2f} s"


def format_offset(seconds: float) -> str:
    """
    Format seconds from a drawing's start as "+mm:ss".
    """
    minutes, rest = divmod(round(seconds), 60)
    return f"+{minutes:02d}:{rest:02d}"


def quote_prompt(prompt: str) -> str:
    """
    Quote a prompt exactly as typed, or say "(empty)" for a blank one.
    """
    return f'"{prompt}"' if prompt.strip() else "(empty)"


def describe_prompt_origin(origin: PromptOrigin | Unavailable, suggestions: Sequence[PromptSuggestionRecord]) -> str:
    """
    Say how a prompt came about, such as "typed" or "suggested 2" by the prompt suggestion's number, or why it is unknown.
    """
    if isinstance(origin, Unavailable):
        return format_value(origin)

    # A typed prompt names no suggestion, and a named one is given by its number in this record or else by its ID.
    if origin.prompt_suggestion is None:
        return str(origin.kind)

    number = next((item.number for item in suggestions if item.id == origin.prompt_suggestion), None)
    return f"{origin.kind} {number}" if number is not None else f"{origin.kind}, prompt suggestion {origin.prompt_suggestion}"


def print_prompt_suggestions(suggestions: tuple[PromptSuggestionRecord, ...] | None, started_at: datetime | None,
                             console: Console) -> None:
    """
    Print the suggester and one line per prompt suggestion, or that an older record has none recorded.

    Args:
        suggestions (tuple[PromptSuggestionRecord, ...] | None): Recorded prompt suggestions, or None in an older record.
        started_at (datetime | None): Drawing start to print offsets from, or None to print times.
        console (Console): Console used for output.
    """
    if suggestions is None:
        console.print("Prompt suggestions: not recorded")
        return

    # Name each suggester once, then each press with its text and list position, or its failure.
    identities = dict.fromkeys(item.suggester for item in suggestions)
    suggesters = [f"{name.adapter} {name.adapter_version}, model {format_value(name.model_id)}" for name in identities]
    if suggesters:
        console.print(f"Prompt suggester: {'; '.join(suggesters)}", markup=False, soft_wrap=True)

    for item in suggestions:
        moment = format_offset((item.requested_at - started_at).total_seconds()) if started_at else item.requested_at.isoformat()
        ran = f"suggester ran {item.suggester_seconds:.2f} s" if item.ran_suggester else "next in the list, suggester not run"
        if item.failure is not None:
            failure = f"failed, {ran}: {item.failure.error}: {item.failure.message}"
            console.print(f"Prompt suggestion {item.number} at {moment}: {failure}", style="red", markup=False, soft_wrap=True)
            continue

        details = f'"{item.text}", list position {item.list_position}, {ran}'
        console.print(f"Prompt suggestion {item.number} at {moment}: {details}", markup=False, soft_wrap=True)


def print_session_header(saved: SavedSession, console: Console) -> None:
    """
    Print a saved session's ID, creation time, Python, platform, hardware, generator setup, packages, and rerun link.

    Args:
        saved (SavedSession): Loaded session.
        console (Console): Console used for output.
    """
    session, environment = saved.session, saved.session.environment
    console.rule(f"Session {session.session_id}")
    if session.name is not None:
        console.print(f"Experiment: {session.name}", markup=False)

    console.print(f"Created: {session.created_at.isoformat()}")
    console.print(f"Python {environment.py_version} on {environment.platform}", markup=False)
    console.print(f"Hardware: {format_machine(environment.hardware)}", markup=False, soft_wrap=True)
    console.print(f"Generator setup: {format_seconds(session.generator_setup_seconds)}", markup=False)
    installed = ", ".join(f"{name} {version}" for name, version in environment.packages.items() if isinstance(version, str))
    console.print(f"Packages: {installed or 'none'}", markup=False, soft_wrap=True)
    if session.rerun_of is not None:
        console.print(f"Rerun of: session {session.rerun_of.session_id} round {session.rerun_of.round_number}")


def print_candidates(record: RoundRecord, console: Console) -> None:
    """
    Print a round's candidates with seed, score, selected mark, and image path.

    Args:
        record (RoundRecord): Round that generated its candidates.
        console (Console): Console used for output.
    """
    table = Table()
    for column in ("#", "Seed", "Score", "Selected", "Candidate image"):
        table.add_column(column)

    # Mark the selected candidates and show a score only where the evaluator gave one.
    selected_ids = record.selection.selected_candidate_ids if record.selection else ()
    assert record.iteration is not None, "A round that generated has its iteration."
    for candidate in record.iteration.result.candidates:
        score = record.scores.get(candidate.id)
        table.add_row(str(candidate.index + 1), format_value(candidate.seed), "" if score is None else f"{score:.3f}",
                      "yes" if candidate.id in selected_ids else "", candidate.image.path)
    console.print(table)


def print_round_record(record: RoundRecord, console: Console) -> None:
    """
    Print a saved round's request, input, preprocessing, timings, and either its result and selection or its failure.

    Args:
        record (RoundRecord): Saved round.
        console (Console): Console used for output.
    """
    # Show what was asked, from which input, and how long each stage took.
    console.rule(f"Round {record.number} ({record.status})")
    if record.request is not None:
        guidance = record.request.guidance
        console.print(f"Prompt: {guidance.prompt}", markup=False, soft_wrap=True)
        console.print(f"Negative prompt: {guidance.negative_prompt or 'none'}", markup=False, soft_wrap=True)
        console.print(f"Requested: {format_controls(guidance.controls)}, seed {format_value(record.request.seed)}", markup=False)

    # Say how the prompt came about, and list the prompt suggestions shown since the previous round.
    console.print(f"Prompt origin: {describe_prompt_origin(record.prompt_origin, record.prompt_suggestions or ())}",
                  markup=False, soft_wrap=True)
    if record.prompt_suggestions != ():
        print_prompt_suggestions(record.prompt_suggestions, None, console)

    sketch_kind = "raw sketch" if record.use_raw else f"processed sketch, rotation {record.rotation}"
    age, source = record.frame_age_seconds, format_value(record.source)
    frame_age = "" if isinstance(age, Unavailable) else f", frame age {age:.2f} s"
    console.print(f"Input: {sketch_kind}, from {record.raw_sketch.path} (source: {source}){frame_age}", markup=False)
    console.print(f"Preprocessing: {', '.join(step.name for step in record.steps) or 'skipped'}", soft_wrap=True)
    console.print(f"Timings: {format_timings(record.timings_seconds, record.total_seconds)}", soft_wrap=True)
    if isinstance(record.total_seconds, Unavailable):
        console.print(OLDER_TIMINGS_NOTE, style="yellow")

    if record.failure is not None:
        failure = record.failure
        console.print(f"Failed during {failure.stage}: {failure.error}: {failure.message}", style="red", markup=False)
        if record.iteration is None:
            return

    # Show the backend, the settings it used, the candidates, and the selection, also of a round that failed after generating.
    assert record.iteration is not None, "A round without a failure has its iteration."
    backend = record.iteration.result.backend
    model = format_value(backend.model_id)
    console.print(f"Backend: {backend.adapter} {backend.adapter_version}, model {model}", markup=False, soft_wrap=True)
    if backend.is_fake:
        console.print("FAKE BACKEND: these images are deterministic noise, not output from a real model.", style="yellow")

    console.print(f"Effective: {format_controls(record.iteration.result.effective.controls)}", markup=False, soft_wrap=True)
    if record.scores:
        console.print(f"Scores: {record.evaluator}, {format_controls(record.score_details)}", markup=False, soft_wrap=True)

    print_candidates(record, console)
    selection = describe_selection(record.iteration, record.selection) if record.selection else "not recorded"
    console.print(f"Selection: {selection}")


def format_duration(seconds: float) -> str:
    """
    Format seconds as "12 min 31 s", or "45 s" under a minute.
    """
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def describe_prompt(suggestion: SuggestionRecord) -> str:
    """
    Quote the prompt exactly as typed, say "(empty)" for a blank one, and mark one the model's token limit cut.
    """
    truncated = suggestion.result is not None and suggestion.result.effective.controls.get("prompt_truncated") is True
    assert suggestion.request is not None, "Only a suggestion with a request has a prompt to describe."
    quoted = quote_prompt(suggestion.request.prompt)
    return f"{quoted} (truncated)" if truncated else quoted


def describe_part_results(decision: FollowDecision) -> str:
    """
    List each part's result by its 1-based number, with the reason when it is undetermined, or the suggestion's own reason.
    """
    if not decision.parts:
        return decision.reason or ""

    words = {FollowResult.FOLLOWED: "followed", FollowResult.NOT_FOLLOWED: "not followed"}
    results = [words.get(part.result) or f"undetermined ({part.reason})" for part in decision.parts]
    return ", ".join(f"part {part.part + 1} {result}" for part, result in zip(decision.parts, results, strict=True))


def describe_window(record: DrawingRecord, suggestion: SuggestionRecord | RevealRecord) -> str:
    """
    Describe a suggestion's or reveal's window: its length and captures, and what ended it, or that it is still open.

    Args:
        record (DrawingRecord): Drawing holding the captures.
        suggestion (SuggestionRecord | RevealRecord): Suggestion or reveal whose window to describe.

    Returns:
        str: One phrase about the window.
    """
    window = suggestion.window
    if window is None:
        return f"Window open, {len(record.captures) - suggestion.baseline_capture} captures so far"

    captures = window.last_capture - suggestion.baseline_capture if window.last_capture else 0
    assert suggestion.shown_at is not None, "Only a shown suggestion has a window."
    seconds = (window.ended_at - suggestion.shown_at).total_seconds()
    return f"Window {format_duration(seconds)}, {captures} captures, ended by {window.end.replace('_', ' ')}"


def print_suggestion(record: DrawingRecord, suggestion: SuggestionRecord, rule: FollowRule | None, console: Console) -> None:
    """
    Print one suggestion in two lines: when, what was asked and returned with its timings, then its result and window.

    Args:
        record (DrawingRecord): Drawing holding the suggestion.
        suggestion (SuggestionRecord): Suggestion to print.
        rule (FollowRule | None): Rule to decide an undecided window with, or None when the drawing has no scores.
        console (Console): Console used for output.
    """
    shown_or_pressed = suggestion.shown_at or suggestion.requested_at
    offset = format_offset((shown_or_pressed - record.started_at).total_seconds())
    origin = describe_prompt_origin(suggestion.prompt_origin, record.prompt_suggestions or ())
    prompt = f"{describe_prompt(suggestion)}, origin {origin}" if suggestion.request else f"no request, origin {origin}"
    if suggestion.failure is not None:
        failure = suggestion.failure
        reason = f"failed during {failure.stage}: {failure.error}: {failure.message}"
        console.print(f"Suggestion {suggestion.number} at {offset}: {prompt}, {reason}", style="red", markup=False)
        return

    # Say what was asked and returned, and how long the model took, apart from any first load.
    timings = suggestion.timings_seconds
    assert suggestion.result is not None, "A suggestion without a failure has its result."
    parts = len(suggestion.result.parts)
    details = [prompt, f"{parts} parts" if parts else "no new strokes", f"seed {format_value(suggestion.result.seed)}"]
    stages = (SuggestionStage.GENERATION, SuggestionStage.MODEL_LOAD)
    details += [f"{stage.replace('_', ' ')} {timings[stage]:.2f} s" for stage in stages if stage in timings]
    console.print(f"Suggestion {suggestion.number} at {offset}: {', '.join(details)}", markup=False, soft_wrap=True)

    # Print the recorded decision, or decide an open or older window from its scores, saying so.
    decision, note = suggestion.decision, ""
    if decision is None and rule is not None:
        decision, note = decide_suggestion(record, suggestion, rule), f", {COMPUTED_NOTE}"
    outcome = f"{decision.result.replace('_', ' ')}{note}: {describe_part_results(decision)}" if decision else "not scored"
    console.print(f"  {outcome}. {describe_window(record, suggestion)}.", markup=False, soft_wrap=True)


def format_stage_timings(timings_seconds: Mapping[str, float]) -> str:
    """
    Format stage timings as a comma-separated list, or say there are none.
    """
    return ", ".join(f"{stage.replace('_', ' ')} {seconds:.2f} s" for stage, seconds in timings_seconds.items()) or "no timings"


def format_share(value: float | Unavailable | None) -> str:
    """
    Format a share with two decimals, or as an unavailable or missing value.
    """
    return f"{value:.2f}" if isinstance(value, int | float) else format_value(value)


def print_prompt_versions(record: DrawingRecord, console: Console) -> None:
    """
    Print the Initial prompt when it differs, then each Prompt version with when it was first and last edited.

    Args:
        record (DrawingRecord): Drawing to print.
        console (Console): Console to print to.

    Returns:
        None: No return value.
    """
    # A drawing saved before single-Prompt drawings has no versions.
    if record.prompt_versions is None:
        console.print("Prompt versions: not recorded")
        return

    # Single-Prompt drawings start their versions with the Initial prompt, and later drawings with an empty Guidance prompt.
    label = "Prompt"
    first_version = record.prompt_versions[0].text if record.prompt_versions else None
    if record.initial_prompt is not None and record.initial_prompt != first_version:
        console.print(f"Initial prompt: {quote_prompt(record.initial_prompt)}", markup=False, soft_wrap=True)
        label = "Guidance"

    # Give each version's text with when it was first and last edited, as offsets from the start.
    for version in record.prompt_versions:
        edited = format_offset(version.first_edit_seconds)
        if version.last_edit_seconds != version.first_edit_seconds:
            edited += f" to {format_offset(version.last_edit_seconds)}"
        console.print(f"{label} version {version.number} at {edited}: {quote_prompt(version.text)}", markup=False, soft_wrap=True)


def print_candidate_counts(record: DrawingRecord, console: Console) -> None:
    """
    Print the revealed candidates and event counts with drop reasons, then each revealed candidate and each failure.

    Args:
        record (DrawingRecord): Drawing to print.
        console (Console): Console to print to.

    Returns:
        None: No return value.
    """
    # Count the revealed candidates and every generation event, with why candidates were dropped.
    events = record.candidate_events or ()
    kinds = Counter(event.kind for event in events)
    reasons = Counter(event.reason.replace("_", " ") for event in events if event.reason is not None)
    revealed = len(record.candidates or ())
    counts = [f"{revealed} revealed", *(f"{kinds[kind]} {kind.replace('_', ' ')}" for kind in CandidateEventKind)]
    counts += [f"drop reasons {', '.join(f'{reason} {count}' for reason, count in reasons.items())}"] if reasons else []
    console.print(f"Candidates: {', '.join(counts)}", markup=False, soft_wrap=True)

    # Name each revealed candidate's job, Prompt version, seed, and timings, then each failure with its message.
    for candidate in record.candidates or ():
        details = f"{candidate.job.replace('_', ' ')} job, Prompt version {candidate.prompt_version}, seed {candidate.seed}"
        ready = f"ready at {format_offset(candidate.generated_seconds)}"
        console.print(f"Candidate {candidate.number} {ready}: {details}, {format_stage_timings(candidate.timings_seconds)}",
                      markup=False, soft_wrap=True)
    for event in (event for event in events if event.kind == CandidateEventKind.FAILED):
        failure = f"Candidate failed at {format_offset(event.seconds_since_start)}: {format_value(event.message)}"
        console.print(failure, style="red", markup=False, soft_wrap=True)


def describe_reveal_decision(record: DrawingRecord, reveal: RevealRecord, decision: FollowDecision) -> str:
    """
    Explain a reveal's decision by its undetermined reason, or by its deciding capture's scores against the rule.

    Args:
        record (DrawingRecord): Drawing holding the scored captures.
        reveal (RevealRecord): Decided reveal.
        decision (FollowDecision): Its recorded or computed decision.

    Returns:
        str: One phrase explaining the decision.
    """
    # An undetermined piece gives its reason, and a decided one its deciding capture's scores against the rule's thresholds.
    piece, rule = decision.parts[0], decision.rule
    if piece.reason is not None or piece.deciding_capture is None:
        return piece.reason or "no usable capture"

    capture = record.captures[piece.deciding_capture - 1]
    scored = next(item for item in capture.reveal_scores or () if item.suggestion == reveal.number)
    assert scored.parts is not None, "A deciding capture scored the piece."
    scores = scored.parts[0]
    coverage, precision = rule.coverage_tolerance_pixels, rule.precision_tolerance_pixels
    coverage_text = f"coverage_{coverage} {format_share(scores.coverage.get(coverage))} against {rule.min_coverage}"
    precision_text = f"precision_{precision} {format_share(scores.precision.get(precision))} against {rule.min_precision}"
    return f"capture {capture.number} {coverage_text}, {precision_text}"


def print_reveal(record: DrawingRecord, reveal: RevealRecord, rule: FollowRule | None, console: Console) -> None:
    """
    Print one reveal in two lines: where and how it was shown with its timings, then its result and window.

    Args:
        record (DrawingRecord): Drawing holding the reveal.
        reveal (RevealRecord): Reveal to print.
        rule (FollowRule | None): Rule to decide an open window with, or None to leave it undecided.
        console (Console): Console to print to.

    Returns:
        None: No return value.
    """
    # Say where the piece was revealed, how it ranked, its size, how long after the request it appeared, and its stage timings.
    offset = format_offset((reveal.shown_at - record.started_at).total_seconds())
    waited_seconds = (reveal.shown_at - reveal.requested_at).total_seconds()
    request = f"lasso {reveal.lasso}" if reveal.request == RevealRequest.LASSO else f"another suggestion in lasso {reveal.lasso}"
    counts = f"{reveal.usable_candidates} usable, {reveal.aligned_candidates} aligned, {reveal.pool_candidates} in the pool"
    details = [request, f"candidate {reveal.candidate}", f"rank {reveal.rank} of {counts}", f"{reveal.pixel_count} pixels"]
    details += [f"shown {waited_seconds:.2f} s after the request", format_stage_timings(reveal.timings_seconds)]
    console.print(f"Reveal {reveal.number} at {offset}: {', '.join(details)}", markup=False, soft_wrap=True)

    # Print the recorded decision, or decide an open window from its scores, saying so.
    decision, note = reveal.decision, ""
    if decision is None and rule is not None:
        decision, note = decide_reveal(record, reveal, rule), f", {COMPUTED_NOTE}"
    outcome = "not scored"
    if decision is not None:
        outcome = f"{decision.result.replace('_', ' ')}{note}: {describe_reveal_decision(record, reveal, decision)}"
    hidden = ""
    if reveal.hidden_at is not None:
        hidden = f" Hidden by a right click at {format_offset((reveal.hidden_at - record.started_at).total_seconds())}."
    console.print(f"  {outcome}. {describe_window(record, reveal)}.{hidden}", markup=False, soft_wrap=True)


def print_hidden_candidates(record: DrawingRecord, rule: FollowRule | None, console: Console) -> None:
    """
    Print a drawing's candidate counts, lassos, and reveals, or say that it recorded none.

    Args:
        record (DrawingRecord): Drawing to print.
        rule (FollowRule | None): Rule to decide open windows with, or None.
        console (Console): Console to print to.

    Returns:
        None: No return value.
    """
    # A drawing saved before hidden candidates has no candidates, lassos, or reveals.
    if record.reveals is None:
        console.print(CANDIDATES_NOT_RECORDED)
        return

    # Give the counts, then each lasso with its capture and status, then each reveal.
    print_candidate_counts(record, console)
    for lasso in record.lassos or ():
        details = f"capture {lasso.capture}, {len(lasso.points)} points, {lasso.status.replace('_', ' ')}"
        details += ", proposed by the system" if lasso.proposed else ""
        console.print(f"Lasso {lasso.number} at {format_offset(lasso.seconds_since_start)}: {details}", markup=False)
    for reveal in record.reveals:
        print_reveal(record, reveal, rule, console)


def describe_drawing_state(record: DrawingRecord) -> str:
    """
    Say how a drawing ended and after how long, or that it is not finished.
    """
    if record.end is None:
        return "not finished"

    assert record.ended_at is not None, "An ended drawing has its end time."
    duration = format_duration((record.ended_at - record.started_at).total_seconds())
    return f"{END_PHRASES[DrawingEnd(record.end)]} after {duration}"


def describe_final_prompt(record: DrawingRecord) -> str:
    """
    Quote the prompt box text at finish with how it came about, or say why there is none.
    """
    prompt = record.final_prompt
    if not isinstance(prompt, str):
        return format_value(prompt)

    assert record.final_prompt_origin is not None, "A final prompt has its origin."
    return f"{quote_prompt(prompt)}, origin {describe_prompt_origin(record.final_prompt_origin, record.prompt_suggestions or ())}"


def print_drawing_record(record: DrawingRecord, console: Console) -> None:
    """
    Print a saved drawing: its state, captures, canvas, suggester, follow method and rule, and each suggestion's result.

    Args:
        record (DrawingRecord): Saved drawing.
        console (Console): Console used for output.
    """
    console.rule(f"Drawing {record.number}")
    final = record.captures[record.final_capture - 1] if record.final_capture else None
    final_text = f", final drawing {(final.canvas or final.raw).path}" if final else ""
    canvas = f"canvas {record.canvas_width}x{record.canvas_height}"
    summary = f"{describe_drawing_state(record)}, {len(record.captures)} captures, {canvas}{final_text}"
    console.print(f"Drawing {record.number}: {summary}", markup=False, soft_wrap=True)

    # Name a study drawing's condition, its Prompt versions, and the final prompt of an ended drawing.
    if record.study is not None:
        console.print(f"Condition: {CONDITION_WORDS[record.study.condition]}")
    print_prompt_versions(record, console)
    if record.end is not None:
        console.print(f"Final prompt: {describe_final_prompt(record)}", markup=False, soft_wrap=True)
    if not record.suggestions_enabled:
        console.print("Suggestions: off")
        return

    # Name the suggester and the follow method, and warn when the parts came from the fake.
    results = [suggestion.result for suggestion in record.suggestions if suggestion.result is not None]
    first = results[0].suggester if results else None
    identity = f", {first.adapter} {first.adapter_version}, model {format_value(first.model_id)}" if first else ""
    method = record.follow_detector
    method_text = f"follow method {method.name} {method.version}" if method else "no follow method, so nothing was scored"
    console.print(f"Suggester: {record.suggester}{identity}, {method_text}", markup=False, soft_wrap=True)
    if any(result.suggester.is_fake for result in results):
        console.print(FAKE_SUGGESTER_WARNING, style="yellow")

    # Name the candidate generator and method, and warn when the pieces came from the fake.
    generator, candidate_method = record.candidate_generator, record.candidate_method
    if generator is not None and candidate_method is not None:
        model = format_value(generator.model_id)
        method_text = f"method {candidate_method.name} {candidate_method.version}"
        console.print(f"Candidate generator: {generator.adapter} {generator.adapter_version}, model {model}, {method_text}",
                      markup=False, soft_wrap=True)
    if generator is not None and generator.is_fake:
        console.print(FAKE_CANDIDATES_WARNING, style="yellow")

    # Name the rule, applying the provisional one to a drawing saved before decisions were recorded.
    rule = record.rule if record.rule is not None else PROVISIONAL_RULE if method else None
    if rule is not None:
        recorded = "Rule" if record.rule is not None else "Rule, not recorded, so show applies the provisional one"
        console.print(f"{recorded}: {rule.describe()}", markup=False, soft_wrap=True)

    print_prompt_suggestions(record.prompt_suggestions, record.started_at, console)
    for suggestion in record.suggestions:
        print_suggestion(record, suggestion, rule, console)
    print_hidden_candidates(record, rule, console)


def print_benchmark_summary(summary: BenchmarkSummary, records: Sequence[RoundRecord], console: Console) -> None:
    """
    Print a benchmark session's round counts, per-stage statistics table, warm-up timings, and caveats.

    Args:
        summary (BenchmarkSummary): Statistics recomputed from the saved rounds.
        records (Sequence[RoundRecord]): The session's saved rounds, for the warm-up timings.
        console (Console): Console used for output.
    """
    # Name the rounds by role, and warn when settings changed between the measured rounds.
    console.rule("Benchmark summary")
    plan = summary.plan
    console.print(f"Plan: {plan.warmup_rounds} warm-up and {plan.measured_rounds} measured rounds")
    for label, numbers in (("Warm-up", summary.warmup_rounds), ("Measured", summary.measured_rounds),
                           ("Failed", summary.failed_rounds)):
        console.print(f"{label} rounds: {', '.join(str(number) for number in numbers) or 'none'}")
    if summary.varying_settings:
        console.print(f"Settings varied across measured rounds: {', '.join(summary.varying_settings)}", style="yellow")

    # Tabulate each stage and the total in seconds, when any measured round completed.
    if not summary.stages:
        console.print("No measured round completed, so there are no statistics.", style="yellow")
    else:
        table = Table()
        for column in ("Stage", "Median", "p95", "Min", "Max", "N"):
            table.add_column(column, justify="left" if column == "Stage" else "right")
        for stage, stage_statistics in summary.stages.items():
            values = (stage_statistics.median_seconds, stage_statistics.p95_seconds, stage_statistics.min_seconds,
                      stage_statistics.max_seconds)
            table.add_row(stage.replace("_", " "), *(f"{value:.2f}" for value in values), str(stage_statistics.count))
        console.print(table)

    # Show each warm-up round separately, since it may include the model load.
    for record in (record for record in records if record.number in summary.warmup_rounds):
        console.print(f"Warm-up round {record.number}: {format_timings(record.timings_seconds, record.total_seconds)}",
                      soft_wrap=True)

    # A 95th percentile from few rounds is an interpolation rather than an observed tail.
    measured = len(summary.measured_rounds)
    if measured < P95_RELIABLE_ROUNDS:
        console.print(f"p95 is interpolated from {measured} rounds, so treat it as indicative.", style="yellow")


def print_comparison(comparison: RerunComparison, console: Console) -> None:
    """
    Print which candidates have identical bytes, each difference from the original round, and the replay limits.

    Args:
        comparison (RerunComparison): Comparison of a rerun round with its original.
        console (Console): Console used for output.
    """
    console.rule("Compared with the original round")
    identical = ", ".join(str(number) for number in comparison.identical_candidates) or "none"
    console.print(f"Candidates with identical bytes: {identical} of {comparison.candidate_count}")
    for difference in comparison.differences:
        console.print(difference, markup=False, soft_wrap=True)

    if not comparison.differences:
        console.print("No differences in backend, settings, or environment.")

    console.print(REPLAY_LIMITS)


def show_session(args: argparse.Namespace, console: Console) -> None:
    """
    Print a saved session's records and integrity problems without creating a generator.

    Args:
        args (argparse.Namespace): Parsed show options.
        console (Console): Console used for output.
    """
    saved = load_session(args.session_folder)
    print_session_header(saved, console)
    for record in saved.rounds:
        print_round_record(record, console)

    for drawing in saved.drawings:
        print_drawing_record(drawing, console)

    # Recompute and print a benchmark session's statistics from its saved rounds.
    if saved.session.benchmark is not None:
        print_benchmark_summary(summarize_benchmark(saved.rounds, saved.session.benchmark), saved.rounds, console)

    # Report missing or changed files, or confirm that all match.
    console.rule("Integrity")
    for problem in saved.problems:
        console.print(problem, style="red", markup=False)

    if not saved.problems:
        console.print(f"All {saved.checked_files} files match their recorded checksums.", style="green")

    # Compare a rerun with its original when the original session is still next to it.
    link = saved.session.rerun_of
    original_folder = saved.folder.parent / link.session_id if link else None
    if link is not None and original_folder is not None and (original_folder / SESSION_FILE).is_file():
        try:
            print_comparison(compare_rounds(load_session(original_folder), link.round_number, saved), console)
        except ExperimentRecordError as error:
            console.print(f"Cannot compare with the original session: {error}", style="yellow", markup=False)
