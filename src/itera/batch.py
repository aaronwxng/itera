"""Bounded scheduling for independent sandbox jobs, with stable result order."""

from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

MAX_WORKERS = 4


def run_batch[T, R](
    jobs: Iterable[T], execute: Callable[[T], R], *, workers: int = 1
) -> list[R]:
    """Keep at most workers jobs outstanding. Drain running calls on errors."""
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    if workers == 1:
        return [execute(job) for job in jobs]

    queue = enumerate(jobs)
    results: dict[int, R] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        try:
            while True:
                while len(pending) < workers:
                    item = next(queue, None)
                    if item is None:
                        break
                    index, job = item
                    pending[pool.submit(execute, job)] = index
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    results[pending.pop(future)] = future.result()
        finally:
            for future in pending:
                future.cancel()
    return [results[i] for i in range(len(results))]
