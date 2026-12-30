import json
from pathlib import Path

import pytest

from itera import profiling


def test_nearest_rank():
    stats = profiling.distribution(reversed(range(1, 101)))
    assert stats == {"count": 100, "mean": 50.5, "p50": 50, "p95": 95, "p99": 99}
    assert profiling.distribution([3])["p99"] == 3
    assert profiling.distribution([]) == {"count": 0}


def test_missing_metrics_excluded_but_failures_count():
    rows = [{"total_s": 1, "cpu_s": 0.1, "execution_s": 0.2}, {"total_s": 2}]
    summary = profiling.summarize(rows, 4)
    assert summary["attempts_per_s"] == 0.5
    assert summary["worker_cpu_percent"] == 50
    assert summary["total_s"]["count"] == 2
    assert summary["execution_s"]["mean"] == 0.2
    assert profiling.summarize(rows[1:], 2)["worker_cpu_percent"] is None
    with pytest.raises(ValueError):
        profiling.summarize(rows, 0)


@pytest.mark.parametrize(
    "data",
    [
        b"no marker",
        b"ready\n{}\n[]",
        b"ready\nnull\n[]",
        b'ready\n{"execution_s":-1,"cpu_s":0,"peak_rss_kib":1}\n[]',
        b'ready\n{"execution_s":NaN,"cpu_s":0,"peak_rss_kib":1}\n[]',
        b'ready\n{"execution_s":0.5,"cpu_s":0,"peak_rss_kib":1}\n"secret"',
    ],
)
def test_untrusted_worker_output(monkeypatch, data):
    def fake(worker, payload, *, timing):
        timing.total_s = 1
        return "ok", data

    monkeypatch.setattr(profiling, "run", fake)
    result = profiling.measure(b"")
    assert result["status"] == "invalid_output"
    assert "execution_s" not in result and "secret" not in str(result)


def test_saved_profile_replays():
    root = Path(__file__).parents[1] / "benchmarks"
    report = json.loads((root / "sandbox-m1.json").read_text())
    rows = report["rows"]
    assert [r["task_id"] for r in rows] == json.loads(
        (root / "humaneval-v1.json").read_text()
    )["development"]
    assert report["summary"] == profiling.summarize(rows, report["elapsed_s"])
    assert report["warmup"]["status"] == "returned"
    for row in rows:
        assert 0 < row["cleanup_s"] < row["total_s"]
        assert set(row) <= {
            "task_id",
            "total_s",
            "cleanup_s",
            "first_output_s",
            "status",
            "execution_s",
            "cpu_s",
            "peak_rss_kib",
        }
