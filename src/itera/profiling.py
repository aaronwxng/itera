"""Sandbox profiling. Worker observations never affect grades."""

import json
from dataclasses import asdict
from hashlib import sha256
from math import ceil, isfinite

from itera.grading import WORKER
from itera.sandbox import RunTiming, run


def measure(payload: bytes, *, fingerprint: bool = False):
    timing = RunTiming()
    status, data = run(WORKER, payload, timing=timing)
    row = asdict(timing)
    row["status"] = status
    if status != "ok":
        return row
    try:
        marker, raw, answers = data.split(b"\n", 2)
        stats = json.loads(raw)
        if marker != b"ready" or not isinstance(stats, dict):
            raise ValueError
        for field in ("execution_s", "cpu_s"):
            value = stats[field]
            if (
                type(value) not in (float, int)
                or not isfinite(value)
                or not 0 <= value <= timing.total_s * 2
            ):
                raise ValueError
        rss = stats["peak_rss_kib"]
        if (
            type(rss) is not int
            or not 0 < rss <= 256 * 1024
            or stats["execution_s"] > timing.total_s
        ):
            raise ValueError
        response = json.loads(answers)
        if fingerprint:
            row["digest"] = sha256(answers).digest()
        if type(response) is list:
            status = "returned"
        elif response in ("invalid_source", "runtime_error"):
            status = response
        else:
            raise ValueError
    except KeyError, ValueError, OverflowError, RecursionError:
        row["status"] = "invalid_output"
        return row
    row.update(
        status=status,
        execution_s=stats["execution_s"],
        cpu_s=stats["cpu_s"],
        peak_rss_kib=rss,
    )
    return row


def distribution(values):
    """Nearest-rank percentiles, including for small samples."""
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return {"count": 0}
    return {
        "count": n,
        "mean": sum(ordered) / n,
        **{f"p{p}": ordered[ceil(n * p / 100) - 1] for p in (50, 95, 99)},
    }


def summarize(rows, elapsed_s):
    if not rows or not isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError("Expected observations and positive elapsed time")
    result = {
        k: distribution(r[k] for r in rows if r.get(k) is not None)
        for k in (
            "total_s",
            "first_output_s",
            "cleanup_s",
            "execution_s",
            "cpu_s",
            "peak_rss_kib",
        )
    }
    wall = sum(r["execution_s"] for r in rows if "execution_s" in r)
    result["worker_cpu_percent"] = (
        100 * sum(r.get("cpu_s", 0) for r in rows) / wall if wall else None
    )
    result["attempts_per_s"] = len(rows) / elapsed_s
    return result
