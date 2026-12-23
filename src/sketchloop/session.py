"""
A sketch session that runs timed rounds, saves their records, and links each round to the previous one.
"""

import time
import uuid

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from sketchloop.candidates import CandidateGenerator
from sketchloop.candidates.pool import PoolPolicy
from sketchloop.candidates.reveal import RevealParams
from sketchloop.domain import (SCHEMA_VERSION, GenerationRequest, Guidance, ImageRef, InvalidSelectionError, Iteration,
                               Rotation, SelectionEvent, SketchLoopError, SketchSource, Unavailable, require, require_duration)
from sketchloop.drawing import GuidedDrawing
from sketchloop.evaluation import Evaluator, NoOpEvaluator
from sketchloop.experiments import (OUTSIDE_SESSION_REASON, SETUP_NOT_MEASURED_REASON, BenchmarkPlan, DrawingStudy,
                                    ExperimentStore, PromptSuggestionRecord, RerunLink, RoundRecord, RoundStage, RoundStatus,
                                    SessionRecord, StoreError, StudyCondition, check_experiment_name, check_prompt_suggestions,
                                    collect_environment, describe_failure, require_known_source, resolve_frame_age,
                                    resolve_prompt_origin)
from sketchloop.follow import FollowDetector
from sketchloop.generation import GenerationOutput, Generator
from sketchloop.preprocessing import (FocusArea, PreprocessedSketch, PreprocessingStep, Preprocessor, SheetStabilizer,
                                      StrokePreprocessor)


@dataclass(frozen=True, slots=True, kw_only=True)
class RoundOutcome:
    """
    What one round produced: its folder, sketches, preprocessing steps, iteration, timings, and scores.
    """
    number: int  # Round number, starting at 1
    folder: Path | None  # Round folder holding the sketches and candidates, None for a store without files
    raw_sketch: ImageRef  # Raw sketch as loaded or captured
    steps: tuple[PreprocessingStep, ...]  # Preprocessing steps applied, empty with --raw
    iteration: Iteration  # Request, result, and link to the previous round
    timings_seconds: Mapping[str, float]  # Duration by stage, with first model loads as model_load
    total_seconds: float  # Capture plus the round's wall time until its files were saved
    scores: Mapping[str, float]  # Evaluator scores by candidate ID, empty with the no-op evaluator


def measure_total_seconds(round_started: float, capture_seconds: float | None) -> float:
    """
    Add the capture time, when given, to the wall time since the round started.
    """
    return time.perf_counter() - round_started + (capture_seconds or 0.0)


def make_session_folder_name() -> str:
    """
    Name a session folder by local date and time plus a short random suffix, so folders sort by time and never clash.
    """
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


class SketchSession:
    """
    Runs successive manual rounds and guided drawings with one generator, linking each round to the previous one.
    """

    def __init__(self, generator: Generator, store: ExperimentStore, evaluator: Evaluator | None = None, *,
                 preprocessor: Preprocessor | None = None, rerun_of: RerunLink | None = None,
                 benchmark: BenchmarkPlan | None = None,
                 generator_setup_seconds: float | Unavailable = Unavailable(SETUP_NOT_MEASURED_REASON),
                 name: str | None = None) -> None:
        """
        Initialize an iterative workflow with shared components and optional replay metadata.

        Args:
            generator (Generator): Image generator reused by the session.
            store (ExperimentStore): Record and artifact storage.
            evaluator (Evaluator | None): Candidate evaluator or None for the default.
            preprocessor (Preprocessor | None): Sketch preprocessor or None for the default.
            rerun_of (RerunLink | None): Source round link or None.
            benchmark (BenchmarkPlan | None): Benchmark plan or None.
            generator_setup_seconds (float | Unavailable): Generator construction time in seconds or an unavailable
                reason.
            name (str | None): Experiment or component name.

        Returns:
            None: No return value.
        """
        # Refuse a bad setup time now, since every round would otherwise fail to save the session record.
        if not isinstance(generator_setup_seconds, Unavailable):
            require_duration(generator_setup_seconds, "Generator setup time")

        # A named experiment's folder is its name, claimed before anything is saved, and other sessions are named by time.
        self.name = check_experiment_name(name) if name is not None else None
        self.session_id = self.name or make_session_folder_name()
        if self.name is not None:
            store.claim_session(self.session_id)

        self.generator = generator
        self.store = store
        self.evaluator = evaluator or NoOpEvaluator()
        self.preprocessor = preprocessor or StrokePreprocessor()
        self.folder = store.locate_session(self.session_id)
        self.rerun_of = rerun_of
        self.benchmark = benchmark
        self.generator_setup_seconds = generator_setup_seconds
        self.rounds: list[RoundOutcome] = []
        self.selections: dict[str, SelectionEvent] = {}
        self.session_record: SessionRecord | None = None
        self.records: list[RoundRecord] = []
        self.drawings: list[GuidedDrawing] = []
        self._pending_prompt_suggestions: list[PromptSuggestionRecord] = []
        self._started_rounds = 0
        self._evaluator_loaded = False

    def ensure_session_record(self) -> None:
        """
        Save session metadata once before writing its rounds or drawings.

        Returns:
            None: No return value.
        """
        # Save the session record once, before the first round's or drawing's files.
        if self.session_record is not None:
            return

        record = SessionRecord(schema_version=SCHEMA_VERSION, session_id=self.session_id, created_at=datetime.now(timezone.utc),
                               environment=collect_environment(), generator_setup_seconds=self.generator_setup_seconds,
                               rerun_of=self.rerun_of, benchmark=self.benchmark, name=self.name)

        # Remember the record only once it is saved, so a failed save is retried by the next round.
        self.store.save_session(record)
        self.session_record = record

    def _prepare_sketch(self, raw_sketch: ImageRef, raw_payload: bytes, rotation: int, use_raw: bool,
                        reuse: PreprocessedSketch | None, timings: dict[str, float]) -> tuple[ImageRef, bytes, tuple[PreprocessingStep, ...]]:  # noqa: E501
        """
        Reuse, preserve, or preprocess a sketch and record preprocessing time.

        Args:
            raw_sketch (ImageRef): Reference to the original sketch.
            raw_payload (bytes): Encoded original sketch bytes.
            rotation (int): Clockwise rotation in degrees.
            use_raw (bool): Whether to keep the sketch without preprocessing.
            reuse (PreprocessedSketch | None): Previously processed sketch to reuse or None.
            timings (dict[str, float]): Stage durations in seconds, updated in place.

        Returns:
            tuple[ImageRef, bytes, tuple[PreprocessingStep, ...]]: Chosen sketch reference, encoded bytes, and
                preprocessing steps.
        """
        # Reuse a stored processed sketch for a rerun, or use the raw sketch when preprocessing is skipped.
        if reuse is not None:
            return reuse.image, reuse.payload, reuse.steps

        if use_raw:
            return raw_sketch, raw_payload, ()

        # Preprocess and time it.
        started = time.perf_counter()
        processed = self.preprocessor.preprocess(raw_payload, rotation)
        timings[RoundStage.PREPROCESSING] = time.perf_counter() - started
        return processed.image, processed.payload, processed.steps

    def _generate(self, request: GenerationRequest, sketch_payload: bytes, timings: dict[str, float]) -> GenerationOutput:
        """
        Generate candidates and separate reported model-load time from generation time.

        Args:
            request (GenerationRequest): Validated generation or suggestion request.
            sketch_payload (bytes): Encoded sketch image bytes.
            timings (dict[str, float]): Stage durations in seconds, updated in place.

        Returns:
            GenerationOutput: Generated candidates and encoded payloads with backend settings.
        """
        # Time the call, and refuse a reported model load longer than the call that contains it.
        started = time.perf_counter()
        output = self.generator.generate(request, sketch_payload)
        elapsed = time.perf_counter() - started
        load_seconds = output.load_seconds or 0.0
        message = f"The backend reported a {load_seconds:.2f} s model load in a {elapsed:.2f} s call. Fix its load_seconds."
        require(load_seconds <= elapsed, message)

        # Record a reported load as its own stage, so generation is only the time spent generating.
        if output.load_seconds is not None:
            timings[RoundStage.MODEL_LOAD] = output.load_seconds

        timings[RoundStage.GENERATION] = elapsed - load_seconds
        return output

    def _load_evaluator(self, timings: dict[str, float]) -> None:
        """
        Load the evaluator once and record its model-load time.

        Args:
            timings (dict[str, float]): Stage durations in seconds, updated in place.

        Returns:
            None: No return value.
        """
        # Load the evaluator's model once, before its first scoring, so evaluation is only the time spent scoring.
        if self._evaluator_loaded:
            return

        started = time.perf_counter()
        self.evaluator.load()
        load_seconds = time.perf_counter() - started
        self._evaluator_loaded = True

        # Count the load as model loading, beside any generator load, and skip evaluators that have nothing to load.
        if type(self.evaluator).load is not Evaluator.load:
            timings[RoundStage.MODEL_LOAD] = timings.get(RoundStage.MODEL_LOAD, 0.0) + load_seconds

    def _list_prompt_suggestions(self, current: tuple[PromptSuggestionRecord, ...]) -> list[PromptSuggestionRecord]:
        """
        List current and earlier prompt suggestions from the session's rounds and drawings.

        Args:
            current (tuple[PromptSuggestionRecord, ...]): Prompt suggestions recorded for the current round.

        Returns:
            list[PromptSuggestionRecord]: Current, earlier-round, and drawing prompt suggestions.
        """
        # Every prompt suggestion of the session: the round's own, then earlier rounds' and every drawing's.
        rounds = [item for record in self.records for item in record.prompt_suggestions or ()]
        drawings = [item for drawing in self.drawings for item in drawing.record.prompt_suggestions or ()]
        return [*current, *rounds, *drawings]

    def run_round(self, raw_sketch: ImageRef, raw_payload: bytes, guidance: Guidance, *, source: SketchSource | Unavailable,
                  rotation: int = Rotation.DEG_000, use_raw: bool = False, n_candidates: int = 1, seed: int | None = None,
                  reuse: PreprocessedSketch | None = None, capture_seconds: float | None = None,
                  frame_age_seconds: float | None = None, prompt_suggestion_id: str | None = None) -> RoundOutcome:
        """
        Preprocess the sketch, generate and score candidates, save the files and record, and link to the previous round.

        Args:
            raw_sketch (ImageRef): Reference to the raw sketch as loaded or captured.
            raw_payload (bytes): Encoded raw sketch bytes.
            guidance (Guidance): Prompt and controls for generation.
            source (SketchSource | Unavailable): Where the raw sketch bytes came from, such as file or webcam.
            rotation (int, optional): Degrees to turn the sketch clockwise before processing. Defaults to 0.
            use_raw (bool, optional): Generate from the raw sketch and skip preprocessing. Defaults to False.
            n_candidates (int, optional): Number of candidates to generate. Defaults to 1.
            seed (int | None, optional): Base seed, or None for the backend default. Defaults to None.
            reuse (PreprocessedSketch | None, optional): Stored processed sketch to generate from, skipping preprocessing.
                Defaults to None.
            capture_seconds (float | None, optional): How long capturing the raw sketch took, or None when it was not
                captured for this round. Defaults to None.
            frame_age_seconds (float | None, optional): Age of a streamed webcam frame when the round started, or None.
                Defaults to None.
            prompt_suggestion_id (str | None, optional): ID of the prompt suggestion the page wrote into its prompt box, or
                None. Defaults to None.

        Returns:
            RoundOutcome: The round's folder, iteration, timings, total time, and scores.
        """
        # Start the round clock first, then refuse values the record could not hold before writing anything.
        round_started = time.perf_counter()
        require_known_source(source)
        recorded_frame_age = resolve_frame_age(source, frame_age_seconds)
        timings: dict[str, float] = {}
        if capture_seconds is not None:
            require_duration(capture_seconds, "Capture time")
            timings[RoundStage.CAPTURE] = capture_seconds

        # Number the round, and take the prompt suggestions shown since the previous one, which only this round records.
        self.ensure_session_record()
        self._started_rounds += 1
        number = self._started_rounds
        started_at = datetime.now(timezone.utc)
        prompt_suggestions, self._pending_prompt_suggestions = tuple(self._pending_prompt_suggestions), []

        # Note how the prompt came about, then fix the fields the record has whether the round completes or fails.
        known = self._list_prompt_suggestions(prompt_suggestions)
        origin = resolve_prompt_origin(guidance.prompt, prompt_suggestion_id, known, started_at, OUTSIDE_SESSION_REASON)
        draft = partial(RoundRecord, schema_version=SCHEMA_VERSION, number=number, started_at=started_at, raw_sketch=raw_sketch,
                        source=source, frame_age_seconds=recorded_frame_age, use_raw=use_raw, rotation=rotation,
                        prompt_suggestions=prompt_suggestions, prompt_origin=origin)
        measure_total = partial(measure_total_seconds, round_started, capture_seconds)
        stage = RoundStage.PREPROCESSING
        steps: tuple[PreprocessingStep, ...] = ()
        request, sketch_payload = None, b""
        output: GenerationOutput | None = None
        iteration: Iteration | None = None
        record: RoundRecord | None = None

        # Run each stage, tracking the active one so a failure record names it.
        try:
            sketch, sketch_payload, steps = self._prepare_sketch(raw_sketch, raw_payload, rotation, use_raw, reuse, timings)

            # Generate, then link to the previous round.
            stage = RoundStage.GENERATION
            request = GenerationRequest(sketch=sketch, guidance=guidance, n_candidates=n_candidates, seed=seed)
            output = self._generate(request, sketch_payload, timings)
            parent_id = self.rounds[-1].iteration.id if self.rounds else None
            iteration = Iteration(parent_id=parent_id, request=request, result=output.result)

            # Score separately from generation and selection, and check the scores by building the record.
            stage = RoundStage.EVALUATION
            self._load_evaluator(timings)
            started = time.perf_counter()
            scores = self.evaluator.evaluate(output.result.candidates, output.payloads, request)
            timings[RoundStage.EVALUATION] = time.perf_counter() - started
            record = draft(status=RoundStatus.COMPLETE, steps=steps, request=request, iteration=iteration,
                           timings_seconds=timings, total_seconds=measure_total(), evaluator=type(self.evaluator).__name__,
                           score_details=self.evaluator.describe_scores(), scores=scores, selection=None, failure=None)

            # Store and time the raw and processed sketches and the candidates, then write the record once with the total.
            stage = RoundStage.SAVING
            started = time.perf_counter()
            files = {raw_sketch.path: raw_payload, sketch.path: sketch_payload} | dict(output.payloads)
            self.store.save_files(self.session_id, number, files)
            timings[RoundStage.SAVING] = time.perf_counter() - started
            record = replace(record, timings_seconds=timings, total_seconds=measure_total())
            self.store.save_round(self.session_id, record, {})
        except Exception as error:
            # Keep a failed record in the history even when it cannot be saved, so the attempt stays visible. A round that
            # failed after generating keeps its images, settings, and seeds, and the scores when scoring finished.
            files = {raw_sketch.path: raw_payload} | ({request.sketch.path: sketch_payload} if request else {})
            files |= dict(output.payloads) if output is not None and iteration is not None else {}
            failed = draft(status=RoundStatus.FAILED, steps=steps, request=request, iteration=iteration, timings_seconds=timings,
                           total_seconds=measure_total(), evaluator=record.evaluator if record else None,
                           score_details=record.score_details if record else {}, scores=record.scores if record else {},
                           selection=None, failure=describe_failure(stage, error))
            self.records.append(failed)

            # Save the failed record and the files made so far, keeping the stage's own error if that save fails too.
            try:
                self.store.save_round(self.session_id, failed, files)
            except StoreError as store_error:
                error.add_note(f"The failed round was not saved either: {store_error}")
            raise

        self.records.append(record)
        folder = self.store.locate_round(self.session_id, number)
        assert not isinstance(record.total_seconds, Unavailable), "A round run here measured its total."
        outcome = RoundOutcome(number=number, folder=folder, raw_sketch=raw_sketch, steps=steps, iteration=iteration,
                               timings_seconds=record.timings_seconds, total_seconds=record.total_seconds, scores=scores)
        self.rounds.append(outcome)
        return outcome

    def record_selection(self, selection: SelectionEvent) -> None:
        """
        Record the person's choice for the latest round.

        Args:
            selection (SelectionEvent): Selection made from the latest round's candidates.
        """
        # Accept a selection only for the latest round, and only once.
        latest_id = self.rounds[-1].iteration.id if self.rounds else None
        if latest_id is None or selection.iteration_id != latest_id or latest_id in self.selections:
            raise InvalidSelectionError("A selection must be for the latest round and recorded once. Run a round first.")

        # Save the round's record with the selection first, so a failed save leaves the choice open for a retry.
        position = [record.iteration.id if record.iteration else None for record in self.records].index(latest_id)
        selected_record = replace(self.records[position], selection=selection)
        self.store.save_round(self.session_id, selected_record, {})
        self.records[position] = selected_record
        self.selections[latest_id] = selection

    def start_drawing(self, candidate_generator: CandidateGenerator | None, *, canvas_width: int, canvas_height: int,
                      save_interval_seconds: float, follow_detector: FollowDetector | None = None,
                      study: DrawingStudy | None = None, initial_prompt: str = "", pool_policy: PoolPolicy | None = None,
                      reveal_params: RevealParams | None = None,
                      sheet_stabilizer: SheetStabilizer | None = None, focus_area: FocusArea | None = None) -> GuidedDrawing:
        """
        Start the next drawing with a fixed canvas and its Initial prompt.

        Args:
            candidate_generator (CandidateGenerator | None): Candidate generator or None without AI.
            canvas_width (int): Canvas width in pixels.
            canvas_height (int): Canvas height in pixels.
            save_interval_seconds (float): Seconds between saved captures.
            follow_detector (FollowDetector | None): Follow detector or None for the default.
            study (DrawingStudy | None): Study condition or None.
            initial_prompt (str): Initial prompt at Start, fixed for the drawing, possibly empty.
            pool_policy (PoolPolicy | None): Candidate pool policy or None for the default.
            reveal_params (RevealParams | None): Reveal settings or None for the default.
            sheet_stabilizer (SheetStabilizer | None): Holder of the sheet every canvas is cut by, or None to cut each
                canvas by its own frame's sheet.
            focus_area (FocusArea | None): Area of the turned frame every canvas looks for the sheet in, or None for the
                whole frame.

        Returns:
            GuidedDrawing: Newly saved open drawing.
        """
        # Allow one open drawing at a time, so captures and suggestions always belong to a single drawing.
        if self.drawings and self.drawings[-1].is_open:
            raise SketchLoopError(f"Drawing {self.drawings[-1].record.number} is still open. Finish it before starting another.")

        # A study drawing offers AI help exactly in the AI condition, checked before anything is saved.
        if study is not None and study.condition == StudyCondition.AI and candidate_generator is None:
            raise SketchLoopError("A study drawing with AI needs a candidate generator. Configure one or choose without AI.")
        if study is not None and study.condition == StudyCondition.NO_AI and candidate_generator is not None:
            raise SketchLoopError("A study drawing without AI cannot have a candidate generator. Start it with none.")

        # Save the session record first, then number the drawing after the earlier ones.
        self.ensure_session_record()
        drawing = GuidedDrawing(self.store, self.session_id, len(self.drawings) + 1, candidate_generator,
                                canvas_width=canvas_width, canvas_height=canvas_height,
                                save_interval_seconds=save_interval_seconds, follow_detector=follow_detector, study=study,
                                initial_prompt=initial_prompt, pool_policy=pool_policy, reveal_params=reveal_params,
                                sheet_stabilizer=sheet_stabilizer, focus_area=focus_area)
        self.drawings.append(drawing)
        return drawing

    def record_prompt_suggestion(self, record: PromptSuggestionRecord) -> PromptSuggestionRecord:
        """
        Number and store a prompt suggestion with its owning drawing or next round.

        Args:
            record (PromptSuggestionRecord): Record to validate, save, or summarize.

        Returns:
            PromptSuggestionRecord: Numbered suggestion stored with its owning drawing or pending round.
        """
        # The open drawing numbers and saves it, and otherwise it waits in memory for the next round.
        if self.drawings and self.drawings[-1].is_open:
            return self.drawings[-1].record_prompt_suggestion(record)

        # Number it after the waiting ones, refusing one pressed before the last, so the next round's record stays valid.
        numbered = replace(record, number=len(self._pending_prompt_suggestions) + 1, after_capture=None)
        check_prompt_suggestions((*self._pending_prompt_suggestions, numbered), "Session")
        self._pending_prompt_suggestions.append(numbered)
        return numbered
