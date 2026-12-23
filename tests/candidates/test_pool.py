"""
Tests of the candidate scheduler's trigger rules and of replacement in the full pool, driven by a fake clock.
"""

import cv2
import hashlib
import numpy as np
import pytest

from dataclasses import replace

from sketchloop.candidates import CandidateRequest
from sketchloop.candidates.generators.fake import FakeCandidateGenerator
from sketchloop.candidates.pool import (CandidateScheduler, DropReason, Job, JobKind, PoolPolicy, PooledCandidate,
                                        add_to_pool, count_stale)
from sketchloop.candidates.reveal import CandidateFit
from sketchloop.domain import ColorMode, ImageRef


POLICY = PoolPolicy()


def run_job(scheduler: CandidateScheduler, at: float, *, pool_count: int = 0, stale_count: int = 0, succeeded: bool = True,
            resolved_lasso: int | None = None) -> Job | None:
    """
    Take the next job at the given time and finish it at once, returning the job taken.
    """
    job = scheduler.take_job(at, pool_count=pool_count, stale_count=stale_count)
    if job is not None:
        scheduler.finish_job(job, at, succeeded=succeeded, resolved_lasso=resolved_lasso)

    return job


def settle(scheduler: CandidateScheduler, start: float, *, has_strokes: bool = True) -> float:
    """
    Feed quiet observations every 0.5 s from the start until the sketch settles, and return the time it settled.
    """
    at = start
    while not scheduler.observe(at, active=False, has_strokes=has_strokes):
        at += 0.5

    return at


def drained_scheduler() -> CandidateScheduler:
    """
    Build a scheduler whose Start batch has already run, so later tests see only their own triggers.
    """
    scheduler = CandidateScheduler(POLICY)
    run_job(scheduler, 0.0)
    run_job(scheduler, 0.0)
    return scheduler


@pytest.mark.sanity
def test_start_batch_runs_on_a_blank_page_and_later_work_needs_strokes() -> None:
    """
    Start queues one batch that runs without strokes, while top-up and change batches wait for strokes.
    """
    scheduler = CandidateScheduler(POLICY)
    kinds = [run_job(scheduler, 0.0).kind for _ in range(POLICY.batch_size)]

    # The Start batch runs at once, on the blank page, with the Start prompt.
    assert kinds == [JobKind.BATCH] * POLICY.batch_size, f"Expected the Start batch, got {kinds}"

    # A settled blank page gets no top-up and no change batch.
    settled_at = settle(scheduler, 1.0, has_strokes=False)
    scheduler.record_change(10_000)
    assert scheduler.take_job(settled_at, pool_count=0) is None, "A blank page must get no further jobs"

    # Once strokes exist and settle, top-up starts.
    scheduler.observe(settled_at + 0.5, active=True, has_strokes=True)
    settled_at = settle(scheduler, settled_at + 1.0)
    assert scheduler.take_job(settled_at, pool_count=2).kind == JobKind.TOP_UP, "Settled strokes must start top-up"


@pytest.mark.sanity
def test_settling_needs_quiet_time_and_two_observations() -> None:
    """
    The sketch settles after settle_seconds without activity and two observations in that time, and activity resets it.
    """
    scheduler = CandidateScheduler(POLICY)
    transitions = [scheduler.observe(at, active=False, has_strokes=True) for at in (0.0, 0.5, 1.0, 1.5, 1.75, 2.0)]

    # It settles exactly once, at 1.75 s.
    assert transitions == [False, False, False, False, True, False], f"Unexpected settle transitions {transitions}"

    # A hand or stroke change unsettles it, and one observation after a long gap is not enough to settle again.
    scheduler.observe(2.5, active=True, has_strokes=True)
    assert not scheduler.is_settled, "Activity must unsettle the sketch"
    assert not scheduler.observe(10.0, active=False, has_strokes=True), "One quiet observation must not settle"
    assert scheduler.observe(10.5, active=False, has_strokes=True) and scheduler.is_settled, "Two observations must settle"


@pytest.mark.sanity
@pytest.mark.parametrize(("new_stroke_pixels", "expected"), [(400, JobKind.BATCH), (399, None), (None, None)])
def test_settled_change_queues_a_batch_at_the_threshold(new_stroke_pixels: int | None, expected: JobKind | None) -> None:
    """
    A settled change of at least change_threshold_pixels queues a batch, and a smaller or unmeasured one does not.
    """
    scheduler = drained_scheduler()
    settled_at = settle(scheduler, 1.0)
    queued = scheduler.record_change(new_stroke_pixels)

    # A full pool rules out top-up, so only a batch can be taken, and record_change says whether it queued one.
    job = scheduler.take_job(settled_at, pool_count=POLICY.pool_size)
    assert (job.kind if job else None) == expected, f"Expected {expected} for {new_stroke_pixels} px, got {job}"
    assert queued == (expected is not None), f"record_change must report the queued batch, got {queued}"


@pytest.mark.sanity
def test_top_up_runs_one_at_a_time_until_full_even_while_drawing() -> None:
    """
    Top-up runs one job at a time until the pool is full of current, aligned candidates, and drawing does not pause it.
    """
    scheduler = drained_scheduler()
    settled_at = settle(scheduler, 1.0)
    running = scheduler.take_job(settled_at, pool_count=2)
    assert running is not None, "A job must be taken"

    # Only one job runs at a time.
    assert running.kind == JobKind.TOP_UP, f"Expected a top-up job, got {running}"
    assert scheduler.take_job(settled_at, pool_count=2) is None, "A second job must wait for the running one"

    # Drawing, or a hand or shadow on the paper, does not pause top-up, which stops only when the pool is full.
    scheduler.observe(settled_at + 0.5, active=True, has_strokes=True)
    scheduler.finish_job(running, settled_at + 0.6, succeeded=True)
    assert run_job(scheduler, settled_at + 0.6, pool_count=3).kind == JobKind.TOP_UP, "Top-up must go on while drawing"
    assert scheduler.take_job(settled_at, pool_count=POLICY.pool_size) is None, "A full pool must get no top-up"

    # A full pool still tops up while it holds a misaligned or old-Prompt candidate.
    stale = run_job(scheduler, settled_at, pool_count=POLICY.pool_size, stale_count=1)
    assert stale.kind == JobKind.TOP_UP, f"A stale candidate in a full pool must start top-up, got {stale}"

    # Replacing stale candidates stops once the pool has turned over once, until a new batch is queued.
    turned_over = [run_job(scheduler, settled_at, pool_count=POLICY.pool_size, stale_count=1) for _ in range(POLICY.pool_size)]
    kinds = [job.kind if job else None for job in turned_over]
    assert kinds == [JobKind.TOP_UP] * (POLICY.pool_size - 1) + [None], f"Expected one turnover of top-ups, got {kinds}"
    scheduler.record_change(POLICY.change_threshold_pixels)
    run_job(scheduler, settled_at)
    run_job(scheduler, settled_at)
    again = run_job(scheduler, settled_at, pool_count=POLICY.pool_size, stale_count=1)
    assert again is not None and again.kind == JobKind.TOP_UP, f"A new batch must allow replacing stale ones again, got {again}"


@pytest.mark.sanity
def test_new_batch_replaces_unstarted_batch_jobs() -> None:
    """
    A batch queued while another has unstarted jobs replaces them, so only the latest sketch's batch runs.
    """
    scheduler = CandidateScheduler(POLICY)
    running = scheduler.take_job(0.0, pool_count=0)
    assert running is not None, "A job must be taken"
    settled_at = settle(scheduler, 0.5)
    scheduler.record_change(1_000)
    scheduler.finish_job(running, settled_at, succeeded=True)
    kinds = [run_job(scheduler, settled_at, pool_count=POLICY.pool_size) for _ in range(POLICY.batch_size + 1)]

    # One new batch runs, not the new batch plus the old one's leftover job.
    expected = [JobKind.BATCH] * POLICY.batch_size + [None]
    assert [job.kind if job else None for job in kinds] == expected, f"Expected one batch only, got {kinds}"


@pytest.mark.sanity
def test_waiting_lasso_goes_first_and_gives_up() -> None:
    """
    A waiting lasso takes the next jobs ahead of a batch, stops after lasso_wait_candidates, and a resolved one stops at once.
    """
    scheduler = CandidateScheduler(POLICY)
    scheduler.wait_for_lasso(1)
    jobs = [run_job(scheduler, 0.0) for _ in range(POLICY.lasso_wait_candidates)]

    # The lasso's jobs come first and name it, then it stops waiting and the Start batch runs.
    assert [(job.kind, job.lasso) for job in jobs] == [(JobKind.LASSO, 1)] * 2, f"Expected lasso jobs, got {jobs}"
    assert scheduler.waiting_lasso is None, "The lasso must give up after its candidates"
    assert run_job(scheduler, 0.0).kind == JobKind.BATCH, "The Start batch must run after the lasso"

    # A lasso resolved by its first job stops waiting, and a reveal for another lasso does not end a newer lasso's wait.
    scheduler.wait_for_lasso(2)
    run_job(scheduler, 0.0, resolved_lasso=2)
    assert scheduler.waiting_lasso is None, "A resolved lasso must stop waiting"
    scheduler.wait_for_lasso(3)
    run_job(scheduler, 0.0, resolved_lasso=2)
    assert scheduler.waiting_lasso == 3, f"Only lasso 3's own reveal may end its wait, got {scheduler.waiting_lasso}"

    # A replaced lasso can be cancelled.
    scheduler.wait_for_lasso(4)
    assert scheduler.cancel_lasso() == 4 and scheduler.waiting_lasso is None, "Cancel must return the waiting lasso"


@pytest.mark.sanity
def test_prompt_edit_is_used_only_after_it_settles() -> None:
    """
    A Prompt edit is adopted prompt_settle_seconds after its last edit, and then queues a batch with the new version.
    """
    scheduler = drained_scheduler()
    settled_at = settle(scheduler, 1.0)
    scheduler.edit_prompt(settled_at, 2)
    scheduler.edit_prompt(settled_at + 1.0, 2)

    # Before it settles, jobs still use version 1, and afterwards a batch uses version 2.
    early = run_job(scheduler, settled_at + 2.0, pool_count=POLICY.pool_size - 1)
    late = run_job(scheduler, settled_at + 2.5, pool_count=POLICY.pool_size)
    assert (early.kind, early.prompt_version) == (JobKind.TOP_UP, 1), f"Expected a version-1 top-up, got {early}"
    assert (late.kind, late.prompt_version) == (JobKind.BATCH, 2), f"Expected a version-2 batch, got {late}"


def make_pooled(index: int, prompt_version: int) -> PooledCandidate:
    """
    Build a pooled fake candidate with a numbered ID and the given Prompt version.
    """
    canvas = np.full((360, 512), 255, dtype=np.uint8)
    cv2.line(canvas, (100, 100), (300, 100), 0, 3)
    payload = cv2.imencode(".png", canvas)[1].tobytes()
    image = ImageRef(path="strokes.png", width=512, height=360, mode=ColorMode.L, media_type="image/png",
                     sha256=hashlib.sha256(payload).hexdigest())
    result = FakeCandidateGenerator().generate(CandidateRequest(strokes=image, prompt="", seed=index), payload)
    return PooledCandidate(id=f"c{index}", job=JobKind.BATCH, prompt_version=prompt_version, prompt="", seed=index,
                           source_seconds=float(index), after_capture=None, generated_seconds=float(index), result=result,
                           candidate_gray=canvas, fit=None)


def make_fit(cost_pixels: float) -> CandidateFit:
    """
    Build a fit with the given cost.
    """
    return CandidateFit(scale=1.0, shift_x=0.0, shift_y=0.0, cost_pixels=cost_pixels)


@pytest.mark.sanity
def test_add_to_pool_replaces_misaligned_then_old_prompt_then_oldest() -> None:
    """
    A full pool gives up its oldest misaligned candidate, then its oldest from an older Prompt version, then its oldest.
    """
    pool = tuple(make_pooled(index, version) for index, version in enumerate((1, 1, 2, 2), start=1))
    fits = {"c1": make_fit(1.0), "c2": make_fit(1.0), "c3": make_fit(9.0), "c4": None}
    options = {"prompt_version": 2, "max_cost": 4.0, "pool_size": 4}

    # Below the pool size the new candidate joins, and misaligned or old-Prompt candidates stay.
    kept, dropped = add_to_pool(pool[:3], make_pooled(5, 2), fits=fits, **options)
    assert [candidate.id for candidate in kept] == ["c1", "c2", "c3", "c5"] and dropped == (), f"Got {kept} and {dropped}"

    # Each new candidate replaces one, misaligned before old-Prompt before oldest, until the pool is current and aligned.
    current, replaced = pool, []
    for index in range(5, 10):
        current, dropped = add_to_pool(current, make_pooled(index, 2), fits=fits, **options)
        replaced += [(candidate.id, reason) for candidate, reason in dropped]
    expected = [("c3", DropReason.MISALIGNED), ("c4", DropReason.MISALIGNED), ("c1", DropReason.OLD_PROMPT),
                ("c2", DropReason.OLD_PROMPT), ("c5", DropReason.OLDEST)]
    assert replaced == expected, f"Unexpected replacements {replaced}"
    stale = count_stale(current, prompt_version=2, fits=fits, max_cost=4.0)
    assert [candidate.id for candidate in current] == ["c6", "c7", "c8", "c9"] and stale == 0, f"Got {current}, {stale} stale"

    # Without strokes nothing is misaligned, and a new candidate that alone is misaligned is the one given up.
    _, dropped = add_to_pool(pool, make_pooled(5, 2), fits=None, **options)
    assert [(candidate.id, reason) for candidate, reason in dropped] == [("c1", DropReason.OLD_PROMPT)], f"Got {dropped}"
    aligned = {"c1": make_fit(1.0), "c2": make_fit(1.0), "c3": make_fit(1.0), "c4": make_fit(1.0), "c5": None}
    _, dropped = add_to_pool(pool, make_pooled(5, 1), fits=aligned, **(options | {"prompt_version": 1}))
    assert [(candidate.id, reason) for candidate, reason in dropped] == [("c5", DropReason.MISALIGNED)], f"Got {dropped}"

    # A candidate drawn over the sketch's own layout is never misaligned, so only its Prompt version or age replaces it.
    in_place = [replace(candidate, result=replace(candidate.result, preserves_layout=True)) for candidate in pool]
    stale = count_stale(in_place, prompt_version=1, fits=fits, max_cost=4.0)
    assert stale == 0, f"Layout-preserving candidates must not be misaligned, got {stale} stale"
