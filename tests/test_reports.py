"""Check the published development evidence without Docker or model downloads."""

import json
from pathlib import Path
from runpy import run_path

import pytest

from itera.baseline import MAX_OUTPUT_TOKENS, PROMPT
from itera.humaneval import SHA256
from itera.inference import REVISION

BENCHMARKS = Path(__file__).parents[1] / "benchmarks"


def read_report(name):
    config, *records = map(json.loads, (BENCHMARKS / name).read_text().splitlines())
    development = json.loads((BENCHMARKS / "humaneval-v1.json").read_text())[
        "development"
    ]
    assert [row["task_id"] for row in records] == development
    assert config["mode"] == "full"
    assert config["dataset"] == SHA256
    assert config["revision"] == REVISION
    assert config["prompt"] == PROMPT
    assert config["max_tokens"] == MAX_OUTPUT_TOKENS
    for row in records:
        assert "text" not in row and "canonical_solution" not in row
        assert row["status"] != "infrastructure_error"
        assert 0 < row["output_tokens"] <= MAX_OUTPUT_TOKENS
    return records


def test_diagnostic_reuses_every_answer():
    raw = read_report("development.jsonl")
    diagnostic = read_report("fence-diagnostic.jsonl")
    for before, after in zip(raw, diagnostic, strict=True):
        for key in ("answer_sha256", "prompt_tokens", "output_tokens", "latency_s"):
            assert before[key] == after[key]
    assert sum(r["unwrapped"] for r in diagnostic) == 99
    assert sum(r["status"] == "passed" for r in diagnostic) == 65
    assert all(r["status"] == "invalid_source" for r in raw)


def test_independent_run_matches_frozen_baseline():
    first = read_report("development.jsonl")
    second = read_report("development-repeat.jsonl")
    for a, b in zip(first, second, strict=True):
        for key in (
            "answer_sha256",
            "status",
            "prompt_tokens",
            "output_tokens",
            "finish_reason",
        ):
            assert a[key] == b[key]


def test_manual_trace_covers_only_development_and_respects_budget():
    from dataclasses import asdict

    from itera.agent import Config

    settings, *records = map(
        json.loads, (BENCHMARKS / "manual.jsonl").read_text().splitlines()
    )
    direct = read_report("fence-diagnostic.jsonl")
    assert settings["config"] == asdict(Config())
    assert settings["extraction"] == "single_python_fence"
    assert settings["dataset"] == SHA256
    assert settings["revision"] == REVISION
    for row, baseline in zip(records, direct, strict=True):
        assert row["task_id"] == baseline["task_id"]
        assert row["status"] != "infrastructure_error"
        turns = row["turns"]
        assert 1 <= len(turns) <= settings["config"]["attempts"]
        assert turns[0]["generation"]["answer_sha256"] == baseline["answer_sha256"]
        remaining = MAX_OUTPUT_TOKENS
        for i, turn in enumerate(turns):
            assert 0 < turn["limit"] == remaining
            assert "text" not in turn["generation"]
            assert "feedback" not in turn["check"]
            assert 0 <= turn["generation"]["output_tokens"] <= remaining
            remaining -= turn["generation"]["output_tokens"]
            if i < len(turns) - 1:
                assert turn["check"]["status"] not in {"passed", "no_examples"}
        status = turns[-1]["check"]["status"]
        if status in {"passed", "no_examples"}:
            assert row["stop"] == status
        elif remaining == 0:
            assert row["stop"] == "budget"
        else:
            assert len(turns) == 2 and row["stop"] == "attempt_limit"


def test_hillclimb_replays_recorded_decisions():
    replay = run_path(str(BENCHMARKS / "replay.py"))["replay"]
    actual = replay()
    assert actual == json.loads((BENCHMARKS / "hillclimb.json").read_text())
    assert [e["score"]["solved"] for e in actual["evaluations"]] == [65, 65, 65, 55]
    assert actual["winner"] == 2
    assert actual["stop"] == "local_optimum"
    assert [d["accepted"] for d in actual["decisions"]] == [True, True, False, False]


def test_search_rejects_incomplete_or_failed_reports(tmp_path, monkeypatch):
    module = run_path(str(BENCHMARKS / "replay.py"))
    read = module["read"]
    monkeypatch.setitem(read.__globals__, "ROOT", tmp_path)
    header, row, *_ = (BENCHMARKS / "manual.jsonl").read_text().splitlines()
    report = tmp_path / "broken.jsonl"
    report.write_text(header)
    with pytest.raises(ValueError):
        read(report.name, ["HumanEval/120"])
    report.write_text(
        header
        + "\n"
        + json.dumps({**json.loads(row), "status": "infrastructure_error"})
    )
    with pytest.raises(ValueError):
        read(report.name, ["HumanEval/120"])


def test_exhaustive_comparison_replays_the_frozen_search(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    compare = run_path(str(BENCHMARKS / "compare.py"))["compare"]
    report = compare()
    assert report == json.loads((BENCHMARKS / "comparison.json").read_text())
    frozen = json.loads((BENCHMARKS / "hillclimb.json").read_text())
    order = report["hillclimb"]["order"]
    assert [report["scores"][i] for i in order] == [
        e["score"] for e in frozen["evaluations"]
    ]
    assert report["hillclimb"]["winner"] == order[frozen["winner"]]
    assert report["exhaustive"]["order"] == list(range(12))
    assert len(report["prefix"]["order"]) == len(order) == 4
    for key in ("hillclimb", "exhaustive", "prefix"):
        strategy = report[key]
        for metric in ("inputs", "outputs", "checks"):
            assert strategy[metric] == sum(
                report["scores"][i][metric] for i in strategy["order"]
            )

    def objective(i):
        s = report["scores"][i]
        return -s["solved"], s["inputs"] + s["outputs"], s["checks"]

    assert report["exhaustive"]["winner"] == min(range(12), key=objective)


def test_exhaustive_trace_has_no_submission_or_feedback():
    _, *rows = map(
        json.loads, (BENCHMARKS / "exhaustive.jsonl").read_text().splitlines()
    )
    assert len(rows) == 800
    for row in rows:
        assert row["fresh_checks"] <= len(row["turns"])
        if row["fresh_revision"]:
            assert len(row["turns"]) == 2
        for turn in row["turns"]:
            assert "text" not in turn["generation"]
            assert "feedback" not in turn["check"]


def test_parallel_grades_match_sequential_in_order():
    settings, *rows = map(
        json.loads, (BENCHMARKS / "parallel-4.jsonl").read_text().splitlines()
    )
    assert settings["workers"] == 4
    assert settings["extraction"] == "diagnostic_single_fence"
    for actual, expected in zip(
        rows, read_report("fence-diagnostic.jsonl"), strict=True
    ):
        assert actual.pop("grading_s") > 0
        expected.pop("grading_s")
        assert actual == expected
