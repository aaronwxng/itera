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


def test_final_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    replay = runpy.run_path(str(ROOT / "final_report.py"))
    results = replay["report"]()
    assert results == json.loads((ROOT / "final-summary.json").read_text())
    assert results["tasks"] == 32
    assert replay["wilson"](0, 32) == [0.0, 0.1072]
    for policy in results["held_out"].values():
        assert policy["solved"] - results["held_out"]["manual"]["solved"] == len(
            policy["gains_vs_manual"]
        ) - len(policy["losses_vs_manual"])


def test_ungraded_validation_pair_must_share_first_answer():
    data = json.loads((ROOT / "validation.json").read_text())
    pair = next(r for r in data["runs"] if r["task_id"] == "HumanEval/130")
    pair["answers"]["first"]["check"]["status"] = "runtime_error"
    pair["answers"]["first"]["generation"]["output_tokens"] = 200
    with pytest.raises(ValueError, match="identical"):
        selection["validate"](data, "validation")


def test_ablation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    ablate = runpy.run_path(str(ROOT / "ablate.py"))["ablate"]
    result = ablate(json.loads((ROOT / "held-out.json").read_text()))
    assert result == json.loads((ROOT / "ablation.json").read_text())
    arms = result["arms"]
    assert arms["check_only"] == {**arms["direct"], "checks": 32}
    assert arms["manual"]["checks"] == 32 + sum(result["retry_triggers"].values())
