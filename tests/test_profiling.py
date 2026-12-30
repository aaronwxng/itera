import json
from pathlib import Path
from runpy import run_path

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


def test_response_comparison_is_opt_in_and_excludes_telemetry(monkeypatch):
    def fake(worker, payload, *, timing):
        timing.total_s = 1
        return (
            "ok",
            b'ready\n{"execution_s":0.5,"cpu_s":0.3,"peak_rss_kib":1}\n' + payload,
        )

    monkeypatch.setattr(profiling, "run", fake)
    assert "digest" not in profiling.measure(b"[1]")
    a = profiling.measure(b"[1]", fingerprint=True)
    b = profiling.measure(b"[2]", fingerprint=True)
    assert a["status"] == b["status"] == "returned"
    assert a["digest"] != b["digest"]


def test_scaling_comparison_rejects_missing_or_divergent_runs(tmp_path):
    root = Path(__file__).parents[1] / "benchmarks"
    compare = run_path(str(root / "scaling_report.py"))["compare"]
    path = root / "scaling-m1.jsonl"
    results = compare(path)
    assert results[1]["speedup"] == 1
    assert results[2]["speedup"] == results[1]["seconds"] / results[2]["seconds"]
    header, *runs = path.read_text().splitlines()
    first = json.loads(runs[0])
    assert all("digest" not in row for run in runs for row in json.loads(run)["rows"])
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text("\n".join([header, *runs[:-1]]))
    with pytest.raises(ValueError, match="complete balanced"):
        compare(invalid)
    first["mismatches"] = ["HumanEval/120"]
    invalid.write_text("\n".join([header, json.dumps(first), *runs[1:]]))
    with pytest.raises(ValueError, match="outcomes differ"):
        compare(invalid)
