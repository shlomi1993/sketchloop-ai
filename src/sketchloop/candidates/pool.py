"""
Pure scheduling of hidden candidate generation and replacement in the full candidate pool, driven by the caller's clock.
"""

import math
import numpy as np

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from sketchloop.candidates import GeneratedCandidate
from sketchloop.candidates.reveal import CandidateFit
from sketchloop.domain import is_count, require


ACTIVITY_STROKE_PIXELS: Final = 40  # Stroke pixels that must change between two observations to count as drawing
ACTIVITY_REACH_PIXELS: Final = 2  # Stroke pixels this close to the other observation's strokes are camera flicker, not drawing


class JobKind(StrEnum):
    """
    Why a candidate generation job runs.
    """
    BATCH = "batch"  # One of the batch queued by Start, a prompt change, or a settled change
    TOP_UP = "top_up"  # One more while the pool is not full or holds a stale candidate
    LASSO = "lasso"  # Generated now for a lasso with no usable candidate


class DropReason(StrEnum):
    """
    Why a candidate left the pool.
    """
    MISALIGNED = "misaligned"  # Replaced in the full pool because its fit to the sketch is missing or over the limit
    OLD_PROMPT = "old_prompt"  # Replaced in the full pool because it came from an older Prompt version
    OLDEST = "oldest"  # Replaced in a pool full of current, aligned candidates as the oldest
    POOL_FULL = "pool_full"  # Among the worst aligned when the pool held too many, only in drawings saved before replacement
    FINISHED = "finished"  # The drawing ended
    RESET = "reset"  # The person reset the suggestions
    SKETCH_CHANGED = "sketch_changed"  # The sketch changed too much between two pauses in drawing


@dataclass(frozen=True, slots=True, kw_only=True)
class PoolPolicy:
    """
    How many candidates the pool keeps and when the scheduler queues, waits for, and retries jobs.
    """
    pool_size: int = 10  # Most candidates kept
    batch_size: int = 2  # Candidates queued by each batch trigger
    change_threshold_pixels: int = 400  # New stroke pixels since the last batch's source that start a new batch
    settle_seconds: float = 1.75  # Quiet time without a hand or change that counts as settled
    prompt_settle_seconds: float = 1.5  # Time after the last Guidance edit before it is used
    lasso_wait_candidates: int = 2  # Candidates generated for a waiting lasso before it gives up
    reset_change_share: float = 0.5  # Share of the sketch's strokes changed between two pauses that replaces the whole pool
    proposal_pause_seconds: float = 4.0  # Time without stroke changes before the system circles the next part
    retry_delay_seconds: float = 5.0  # Pause after a failed job, a constant rather than a setting
    max_consecutive_failures: int = 3  # Failed jobs in a row that make the runner unavailable, a constant

    def __post_init__(self) -> None:
        """
        Validate that counts are whole numbers in range and times are finite seconds of at least 0.
        """
        # Counts are whole numbers in range, and times are finite seconds of at least 0.
        require(is_count(self.pool_size, 1), f"Pool size must be an int >= 1, got {self.pool_size!r}.")
        valid_batch = is_count(self.batch_size, 1) and self.batch_size <= self.pool_size
        require(valid_batch, f"Batch size must be an int from 1 to the pool size, got {self.batch_size!r}.")
        for name in ("change_threshold_pixels", "lasso_wait_candidates", "max_consecutive_failures"):
            require(is_count(getattr(self, name), 1), f"Pool policy {name} must be an int >= 1, got {getattr(self, name)!r}.")
        share = self.reset_change_share
        valid_share = isinstance(share, int | float) and not isinstance(share, bool) and 0 < share <= 1
        require(valid_share, f"Pool policy reset_change_share must be a number above 0 and at most 1, got {share!r}.")
        for name in ("settle_seconds", "prompt_settle_seconds", "proposal_pause_seconds", "retry_delay_seconds"):
            seconds = getattr(self, name)
            valid_seconds = isinstance(seconds, int | float) and not isinstance(seconds, bool) and math.isfinite(seconds)
            require(valid_seconds and seconds >= 0, f"Pool policy {name} must be finite seconds >= 0, got {seconds!r}.")


@dataclass(frozen=True, slots=True, kw_only=True)
class Job:
    """
    One candidate generation job: its kind, Prompt version, and the lasso waiting for it.
    """
    kind: JobKind  # Why the job runs
    prompt_version: int  # Prompt version the job uses
    lasso: int | None  # Lasso waiting for this job, None for batch and top-up


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PooledCandidate:
    """
    A hidden candidate in the pool with its source, prompt, timing, and latest fit to the sketch.
    """
    id: str  # Unique candidate ID
    job: JobKind  # Kind of job that generated it
    prompt_version: int  # Prompt version it was generated from
    prompt: str  # Guidance prompt text of that version
    seed: int  # Seed it was generated with
    source_seconds: float  # Seconds from the drawing's start to the canvas it was generated from
    after_capture: int | None  # Last capture saved before that canvas, None before the first capture
    generated_seconds: float  # Seconds from the drawing's start to when it was ready
    result: GeneratedCandidate  # The generator's result with its bytes
    candidate_gray: np.ndarray  # Output in grayscale, cropped to the canvas
    fit: CandidateFit | None  # Fit to the latest settled canvas, None before strokes exist or when not fitted
    outlines: tuple[np.ndarray, ...] = ()  # Lines traced from the image in canvas pixels, empty when it moves off the sketch


class CandidateScheduler:
    """
    Decide which candidate job runs next from observations, prompt edits, lassos, and job results.
    """

    def __init__(self, policy: PoolPolicy, *, prompt_version: int = 1) -> None:
        """
        Start with the Start batch queued and nothing running.

        Args:
            policy (PoolPolicy): Pool size, batch size, and timing rules.
            prompt_version (int, optional): Prompt version jobs use at the start. Defaults to 1.

        Returns:
            None: No return value.
        """
        self._policy = policy
        self._prompt_version = prompt_version  # Version jobs use now
        self._batch_prompt_version = prompt_version  # Version of the latest batch, starting with the Start batch
        self._pending_prompt: tuple[int, float] | None = None  # Edited version and its last edit time, until adopted
        self._batch_left = policy.batch_size  # Unstarted batch jobs, starting with the Start batch on any canvas
        self._stale_top_ups = 0  # Top-ups that replaced a stale candidate in a full pool since the latest batch was queued
        self._running: Job | None = None
        self._retry_at: float | None = None
        self._consecutive_failures = 0
        self._waiting_lasso: int | None = None
        self._lasso_jobs_finished = 0
        self._has_strokes = False
        self._settled = False
        self._quiet_since: float | None = None  # Time of the last active observation, or of the first one
        self._quiet_times: list[float] = []  # Times of quiet observations since then

    @property
    def is_settled(self) -> bool:
        """
        Return whether the sketch has been quiet long enough to count as settled.
        """
        return self._settled

    @property
    def waiting_lasso(self) -> int | None:
        """
        Return the lasso waiting for a candidate, or None.
        """
        return self._waiting_lasso

    @property
    def prompt_version(self) -> int:
        """
        Return the Prompt version jobs use now.
        """
        return self._prompt_version

    @property
    def is_unavailable(self) -> bool:
        """
        Return whether enough jobs failed in a row to stop generating.
        """
        return self._consecutive_failures >= self._policy.max_consecutive_failures

    def measure_quiet_seconds(self, at: float) -> float:
        """
        Return how long the sketch has gone without activity at the clock time, 0 before any observation.
        """
        return at - self._quiet_since if self._quiet_since is not None else 0.0

    def observe(self, at: float, *, active: bool, has_strokes: bool) -> bool:
        """
        Note one observation of the canvas and say whether the sketch has just settled.

        Args:
            at (float): Clock time of the observation in seconds.
            active (bool): Whether strokes changed or a hand was seen.
            has_strokes (bool): Whether the canvas holds any strokes.

        Returns:
            bool: True only on the observation where the sketch becomes settled.
        """
        # Activity, a stroke change or a hand, restarts the quiet time.
        self._has_strokes = has_strokes
        if active:
            self._settled, self._quiet_since, self._quiet_times = False, at, []
            return False

        # Settled once the quiet time lasts settle_seconds with at least two observations inside it.
        if self._quiet_since is None:
            self._quiet_since = at
        self._quiet_times.append(at)
        window_start = at - self._policy.settle_seconds
        self._quiet_times = [moment for moment in self._quiet_times if moment >= window_start]
        settled = at - self._quiet_since >= self._policy.settle_seconds and len(self._quiet_times) >= 2
        just_settled = settled and not self._settled
        self._settled = settled
        return just_settled

    def record_change(self, new_stroke_pixels: int | None) -> bool:
        """
        Queue a new batch when a settled change adds enough new stroke pixels, and say whether it did.

        Args:
            new_stroke_pixels (int | None): New stroke pixels since the last batch's source, or None when not measured.

        Returns:
            bool: Whether a new batch was queued.
        """
        # A large enough settled change replaces any unstarted batch jobs, so the latest sketch wins, and says it queued one.
        if new_stroke_pixels is None or not self._has_strokes or new_stroke_pixels < self._policy.change_threshold_pixels:
            return False

        self._queue_batch()
        return True

    def edit_prompt(self, at: float, version: int) -> None:
        """
        Remember an edited Prompt version and when it was edited, to adopt once it has rested.
        """
        self._pending_prompt = (version, at)

    def wait_for_lasso(self, lasso: int) -> None:
        """
        Make the lasso wait for candidates generated for it.
        """
        self._waiting_lasso, self._lasso_jobs_finished = lasso, 0

    def cancel_lasso(self) -> int | None:
        """
        Stop waiting for a lasso and return it, or None when none was waiting.
        """
        lasso, self._waiting_lasso = self._waiting_lasso, None
        return lasso

    def _queue_batch(self) -> None:
        """
        Queue a full batch with the current Prompt version, which also lets top-up replace stale candidates again.
        """
        self._batch_left = self._policy.batch_size
        self._batch_prompt_version = self._prompt_version
        self._stale_top_ups = 0

    def restart_batch(self) -> None:
        """
        Queue a fresh batch for a sketch that changed too much, replacing any unstarted batch jobs.
        """
        self._queue_batch()

    def _adopt_prompt(self, at: float) -> None:
        """
        Adopt a rested Prompt edit and queue a batch when its version is newer than the last batch's.
        """
        # A Guidance edit is used once it has rested, and a newer version than the last batch's queues a batch once strokes exist.
        if self._pending_prompt is not None and at - self._pending_prompt[1] >= self._policy.prompt_settle_seconds:
            self._prompt_version, self._pending_prompt = self._pending_prompt[0], None
        if self._prompt_version > self._batch_prompt_version and self._has_strokes:
            self._queue_batch()

    def take_job(self, at: float, *, pool_count: int, stale_count: int = 0) -> Job | None:
        """
        Start the next job when one may run: a waiting lasso first, then batch jobs, then a top-up.

        Args:
            at (float): Clock time in seconds.
            pool_count (int): Candidates in the pool.
            stale_count (int, optional): Pool candidates misaligned or from an older Prompt version. Defaults to 0.

        Returns:
            Job | None: The started job, or None when no job may run now.
        """
        # One job at a time, none during the retry delay, and none once failures made the runner unavailable.
        if self._running is not None or self.is_unavailable or (self._retry_at is not None and at < self._retry_at):
            return None

        # A waiting lasso goes first, then batch jobs, then top-up once strokes exist, even while a hand or a shadow is on the
        # paper, until the pool is full of current, aligned candidates. A full pool replaces stale candidates only until it has
        # turned over once since the latest batch, so a sketch that no candidate fits does not keep the model busy.
        self._adopt_prompt(at)
        is_full = pool_count >= self._policy.pool_size
        replaces_stale = is_full and stale_count > 0 and self._stale_top_ups < self._policy.pool_size
        needs_candidate = not is_full or replaces_stale
        if self._waiting_lasso is not None:
            self._running = Job(kind=JobKind.LASSO, prompt_version=self._prompt_version, lasso=self._waiting_lasso)
        elif self._batch_left > 0:
            self._batch_left -= 1
            self._running = Job(kind=JobKind.BATCH, prompt_version=self._prompt_version, lasso=None)
        elif self._has_strokes and needs_candidate:
            self._stale_top_ups += replaces_stale
            self._running = Job(kind=JobKind.TOP_UP, prompt_version=self._prompt_version, lasso=None)
        return self._running

    def finish_job(self, job: Job, at: float, *, succeeded: bool, resolved_lasso: int | None = None) -> None:
        """
        End the running job, counting failures and resolving the waiting lasso when this job settles it.

        Args:
            job (Job): Job that ended.
            at (float): Clock time in seconds.
            succeeded (bool): Whether the job produced a candidate.
            resolved_lasso (int | None, optional): Lasso the job's candidate revealed in, or None. Defaults to None.

        Returns:
            None: No return value.
        """
        # Count failures in a row, pausing after each, and retry a failed batch job with a new job.
        self._running = None
        if succeeded:
            self._consecutive_failures, self._retry_at = 0, None
        else:
            self._consecutive_failures += 1
            self._retry_at = at + self._policy.retry_delay_seconds
            if job.kind == JobKind.BATCH:
                self._batch_left += 1

        # Any result can resolve the waiting lasso, named so a reveal for a replaced lasso cannot end a newer one's wait.
        if resolved_lasso is not None and resolved_lasso == self._waiting_lasso:
            self._waiting_lasso = None
        elif job.kind == JobKind.LASSO and job.lasso == self._waiting_lasso:
            self._lasso_jobs_finished += 1
            if self._lasso_jobs_finished >= self._policy.lasso_wait_candidates:
                self._waiting_lasso = None


def find_stale_reason(candidate: PooledCandidate, *, prompt_version: int, fits: Mapping[str, CandidateFit | None] | None,
                      max_cost: float) -> DropReason | None:
    """
    Say why a pooled candidate should be replaced first, or None when it is current and aligned.

    Args:
        candidate (PooledCandidate): Candidate to judge.
        prompt_version (int): Current Prompt version.
        fits (Mapping[str, CandidateFit | None] | None): Fits by candidate ID to the latest settled canvas, or None
            before strokes exist.
        max_cost (float): Highest fit cost in pixels that still counts as aligned.

    Returns:
        DropReason | None: MISALIGNED or OLD_PROMPT, or None when the candidate is not stale.
    """
    # Without fits there are no strokes yet, and a candidate added after the latest fit is judged at the next one.
    # A candidate drawn over the sketch's own layout is never misaligned, since its cost only reports coverage.
    if fits is not None and candidate.id in fits and not candidate.result.preserves_layout:
        fit = fits[candidate.id]
        if fit is None or fit.cost_pixels > max_cost:
            return DropReason.MISALIGNED

    return DropReason.OLD_PROMPT if candidate.prompt_version < prompt_version else None


def count_stale(pool: Sequence[PooledCandidate], *, prompt_version: int, fits: Mapping[str, CandidateFit | None] | None,
                max_cost: float) -> int:
    """
    Count the pool's candidates that are misaligned or from an older Prompt version.
    """
    return sum(find_stale_reason(candidate, prompt_version=prompt_version, fits=fits, max_cost=max_cost) is not None
               for candidate in pool)


def choose_replaced(pool: Sequence[PooledCandidate], *, prompt_version: int, fits: Mapping[str, CandidateFit | None] | None,
                    max_cost: float) -> tuple[PooledCandidate, DropReason]:
    """
    Choose the candidate a full pool gives up: oldest misaligned, then oldest from an older Prompt, then oldest.

    Args:
        pool (Sequence[PooledCandidate]): Candidates oldest first.
        prompt_version (int): Current Prompt version.
        fits (Mapping[str, CandidateFit | None] | None): Fits by candidate ID, or None before strokes exist.
        max_cost (float): Highest fit cost in pixels that still counts as aligned.

    Returns:
        tuple[PooledCandidate, DropReason]: The replaced candidate and why.
    """
    # The oldest misaligned candidate goes first, then the oldest from an older Prompt version, then the oldest.
    reasons = [find_stale_reason(candidate, prompt_version=prompt_version, fits=fits, max_cost=max_cost) for candidate in pool]
    for wanted in (DropReason.MISALIGNED, DropReason.OLD_PROMPT):
        if wanted in reasons:
            return pool[reasons.index(wanted)], wanted

    return pool[0], DropReason.OLDEST


def add_to_pool(pool: Sequence[PooledCandidate], candidate: PooledCandidate, *, prompt_version: int,
                fits: Mapping[str, CandidateFit | None] | None, max_cost: float,
                pool_size: int) -> tuple[tuple[PooledCandidate, ...], tuple[tuple[PooledCandidate, DropReason], ...]]:
    """
    Add a candidate to the pool, replacing candidates while the pool holds more than its size.

    Args:
        pool (Sequence[PooledCandidate]): Candidates oldest first.
        candidate (PooledCandidate): New candidate.
        prompt_version (int): Current Prompt version.
        fits (Mapping[str, CandidateFit | None] | None): Fits by candidate ID, or None before strokes exist.
        max_cost (float): Highest fit cost in pixels that still counts as aligned.
        pool_size (int): Most candidates the pool keeps.

    Returns:
        tuple[tuple[PooledCandidate, ...], tuple[tuple[PooledCandidate, DropReason], ...]]: The kept candidates oldest
            first, and each dropped candidate with its reason.
    """
    # The pool runs oldest first, and a full one gives up a candidate for the new one, which can itself go when it is the worst.
    kept = [*pool, candidate]
    dropped: list[tuple[PooledCandidate, DropReason]] = []
    while len(kept) > pool_size:
        replaced, reason = choose_replaced(kept, prompt_version=prompt_version, fits=fits, max_cost=max_cost)
        kept.remove(replaced)
        dropped.append((replaced, reason))
    return tuple(kept), tuple(dropped)
