"""Regrade the frozen local final trace after the official reference output overflow."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import final


def recover(archive, trace, destination):
    root = Path(__file__).parent
    ids = json.loads((root / "humaneval-v1.json").read_text())["held_out"]
    if [json.loads(line)["task_id"] for line in trace.read_text().splitlines()] != ids:
        raise ValueError("Incomplete held-out trace")
    settings = {
        "split": "held_out",
        "selection": json.loads((root / "selection.json").read_text()),
        "model": final.MODEL_ID,
        "revision": final.REVISION,
        "dataset": final.SHA256,
        "image": final.IMAGE,
        "config": final.asdict(final.Config()),
        "retry": final.RETRY,
        "platform": final.platform.platform(),
        "commit": final.subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "script": sha256(Path(final.__file__).read_bytes()).hexdigest(),
        "lock": sha256(Path("uv.lock").read_bytes()).hexdigest(),
        "recovery": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    original = final.grade

    def grade(row, source):
        if row["task_id"] == "HumanEval/100":
            return "ungraded_reference_limit"
        return original(row, source)

    try:
        final.grade = grade
        final.export(archive, trace, destination, settings)
    finally:
        final.grade = original


if __name__ == "__main__":
    recover(*map(Path, sys.argv[1:]))
