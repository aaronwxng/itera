import json
import runpy
from hashlib import sha256
from pathlib import Path

import pytest

from itera.inference import MODEL_ID, REVISION

ROOT = Path(__file__).resolve().parents[1]
REPORT = json.loads((ROOT / "benchmarks/integrations.json").read_text())


@pytest.mark.parametrize("name", ["support", "retrieval"])
def test_integration_report(name):
    assert (REPORT["model"], REPORT["revision"]) == (MODEL_ID, REVISION)
    folder = ROOT / "examples/agents"
    report = REPORT[name]
    for filename, digest in report["sha256"].items():
        assert sha256((folder / filename).read_bytes()).hexdigest() == digest

    def inputs(split):
        cases = json.loads((folder / f"{name}-{split}.json").read_text())
        return {json.dumps(case["input"], sort_keys=True) for case in cases}

    assert inputs("dev").isdisjoint(inputs("eval"))
    dev = report["development"]
    assert len(inputs("dev")) == dev["examples"]
    assert len(dev["evaluations"]) == 4
    best = max(dev["evaluations"], key=lambda row: row["score"])
    for label, candidate in [("initial", dev["evaluations"][0]), ("selected", best)]:
        result = report["evaluation"][label]
        assert result["config"] == candidate["config"]
        assert result["examples"] == len(inputs("eval"))


def test_support_cli_reproduces_report():
    compare = runpy.run_path(str(ROOT / "benchmarks/integrations.py"))["compare"]
    assert compare("support") == REPORT["support"]
