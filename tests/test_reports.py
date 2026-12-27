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
