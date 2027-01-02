import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
selection = runpy.run_path(str(ROOT / "select_policy.py"))


def test_validation_selection():
    raw = (ROOT / "validation.json").read_bytes()
    assert selection["select"](raw) == json.loads((ROOT / "selection.json").read_text())


@pytest.mark.parametrize(
    "fault",
    ["missing_task", "wrong_split", "excess_tokens", "missing_retry", "infrastructure"],
)
def test_reject_invalid_comparison(fault):
    data = json.loads((ROOT / "validation.json").read_text())
    answers = data["runs"][0]["answers"]
    if fault == "missing_task":
        data["runs"].pop()
    elif fault == "wrong_split":
        data["settings"]["split"] = "held_out"
    elif fault == "excess_tokens":
        answers["first"]["generation"]["output_tokens"] = 513
    elif fault == "missing_retry":
        answers.pop("revision", None)
        answers["first"]["generation"]["output_tokens"] = 100
        answers["first"]["check"]["status"] = "wrong_example"
    else:
        answers["first"]["status"] = "infrastructure_error"
    with pytest.raises(ValueError):
        selection["validate"](data, "validation")


def test_manual_submits_last_even_if_worse():
    first = {
        "generation": {"prompt_tokens": 10, "output_tokens": 100},
        "status": "passed",
    }
    retry = {
        "generation": {"prompt_tokens": 60, "output_tokens": 40},
        "status": "wrong_plus",
    }
    runs = [{"answers": {"first": first, "revision": retry}}]
    assert selection["score"](runs, "manual") == (
        {"solved": 0, "inputs": 70, "outputs": 140, "checks": 2},
        [False],
    )
    assert selection["score"](runs, "direct") == (
        {"solved": 1, "inputs": 10, "outputs": 100, "checks": 0},
        [True],
    )
