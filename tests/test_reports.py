"""Check the published development evidence without Docker or model downloads."""

import json
from pathlib import Path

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
