from threading import Barrier, Event

import pytest

from itera.batch import run_batch


def test_overlap_bounded_submission_and_order():
    first_two = Barrier(2, timeout=5)
    release = Event()

    def execute(i):
        if i < 2:
            first_two.wait()
        if i == 0:
            assert release.wait(5)
        if i == 2:
            release.set()
        return i * i

    # The third job has to start before the first one finishes.
    assert run_batch(range(6), execute, workers=2) == [0, 1, 4, 9, 16, 25]


def test_failure_drains_started_tasks_and_stops_reading():
    started = Barrier(2, timeout=5)
    cleaned = Event()

    def jobs():
        yield 0
        yield 1
        raise AssertionError("read past failed batch")

    def execute(i):
        started.wait()
        if i == 0:
            raise RuntimeError("worker failed")
        cleaned.set()

    def fail(_):
        raise RuntimeError("stop")

    # Drain active work and separately check bounded input consumption.
    with pytest.raises(RuntimeError, match="worker failed"):
        run_batch([0, 1], execute, workers=2)
    assert cleaned.is_set()
    with pytest.raises(RuntimeError):
        run_batch(jobs(), fail, workers=2)


@pytest.mark.parametrize("workers", [0, -1, True, 1.5, 5])
def test_invalid_bound(workers):
    with pytest.raises(ValueError):
        run_batch([], str, workers=workers)


def test_sequential_and_empty():
    assert run_batch([], str, workers=2) == []
    assert run_batch([3, 1, 2], str) == ["3", "1", "2"]
