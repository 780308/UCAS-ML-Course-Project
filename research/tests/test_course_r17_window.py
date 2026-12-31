"""Synthetic scheduling, timing, empty result and prior allocation regressions."""
from datetime import datetime, timedelta, timezone
import pytest
import course_r17_window as w


def minute(x):
    return (datetime(2027, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=x)).isoformat()


def frozen():
    ledger = [
        dict(sha256=f"{i:064x}", member=f"clips/example_{i:03}.mp4",
             source_order=i, group=i % 5, course_use="internal_coursework",
             decision="related_candidate" if 26 <= i <= 98 else "reserved",
             contact="outside_controlled_prior_exposure_scope", protections=[])
        for i in range(1, 161)]
    def arm(offset, n):
        return [dict(ledger[offset + i], ordinal=i + 1) for i in range(n)]
    return dict(seed=42, ledger=ledger, selection_scope="related_internal_training_side_only",
                method=arm(25, 6), pilot=arm(31, 5))


def test_nonadditive_time_and_completion():
    assert w.active_seconds([(minute(1), minute(3)), (minute(2), minute(5))]) == 240
    assert w.active_clock(minute(0), minute(400), [
        (minute(15), minute(17)), (minute(16), minute(55))]) == 21600
    with pytest.raises(ValueError):
        w.active_clock(minute(0), minute(400), [(minute(15), minute(401))])
    assert w.may_open(21599.99, pending=False, previous_pass=True)
    for count, pending, prev, paused in [(21600, False, True, False),
                                         (1, True, True, False), (1, False, False, False),
                                         (1, False, True, True)]:
        assert not w.may_open(count, pending=pending, previous_pass=prev, paused=paused)
    # Elapsed time governs new admissions only. Already admitted workers can finish.
    opts = dict(closed=False, already_started=False, first_approved=True)
    assert w.may_run(4, [1, 2, 3, 4, 5], **opts)
    for opt in (dict(closed=True), dict(already_started=True),
                dict(first_approved=False), dict(blocked=True)):
        assert not w.may_run(4, [1, 2, 3, 4, 5], **(opts | opt))
    assert not w.may_run(1, [6, 7], **opts)


def test_frozen_order_keeps_empty_positions_and_blocks():
    src = frozen()
    scheduled = w.plan(src, set(), [src["ledger"][37]["sha256"]])
    assert len(w.batch(scheduled, "method", 1)) == 6
    assert len(w.batch(scheduled, "production", 13)) == 2
    first = w.batch(scheduled, "production", 1)
    assert [r["item"]["source_order"] for r in first] == list(range(37, 42))
    assert [r["blocked"] for r in first] == [False, True, False, False, False]
    src["pilot"][1], src["pilot"][0] = src["pilot"][0], src["pilot"][1]
    with pytest.raises(ValueError):
        w.plan(src, set())


@pytest.mark.parametrize("field,value", [("course_use","unknown"),
    ("protections",["conflict"]), ("member","clips/istanbul_000.mp4"),
    ("contact","exposed"), ("source_order",10)])
def test_intake_isolation(field, value):
    src = frozen()
    src["ledger"][37][field] = value
    with pytest.raises(ValueError):
        w.plan(src, set())
    src = frozen()
    with pytest.raises(ValueError):
        w.plan(src, {src["ledger"][39]["sha256"]})


def test_empty_requires_independent_worker_checks():
    zero = dict(samples=0, tasks={"T1":{"valid":0}})
    empty = dict(status="empty_dataset")
    assert w.outcome(zero, empty, 1, False) == "true_zero"
    sampled = dict(samples=0, tasks={"T1":{"valid":1}})
    assert w.outcome(sampled, empty, 1, False) == "sampled_out"
    assert w.outcome(dict(samples=1,tasks={"T1":{"valid":4}}),
                     dict(status="completed"), 0, True) == "completed"
    for rc, is_file, header in [(0, False, empty), (1, True, empty),
                                  (1, False, dict(status="failed"))]:
        with pytest.raises(ValueError):
            w.outcome(zero, header, rc, is_file)
