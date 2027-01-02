"""Remove revision then verification from the shared held-out trace."""

import json
from collections import Counter

from select_policy import ROOT, score, validate


def ablate(data):
    validate(data, "held_out")
    runs = data["runs"]
    baseline = score(runs, "manual")[1]
    rows = {}
    for name in ("manual", "check_only", "direct"):
        costs, answers = score(runs, name)
        pairs = list(zip(baseline, answers, strict=True))
        rows[name] = {
            **costs,
            "gained": pairs.count((False, True)),
            "lost": pairs.count((True, False)),
        }
    triggers = Counter(
        r["answers"]["first"]["check"]["status"]
        for r in runs
        if "revision" in r["answers"]
    )
    return {"arms": rows, "retry_triggers": dict(triggers), "graded": len(baseline)}


if __name__ == "__main__":
    print(
        json.dumps(ablate(json.loads((ROOT / "held-out.json").read_text())), indent=2)
    )
