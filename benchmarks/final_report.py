"""Replay the final comparison from redacted traces without Docker or MLX."""

import json
from hashlib import sha256
from math import sqrt

from select_policy import ROOT, score, select, validate

from itera.humaneval import SHA256
from itera.inference import MODEL_ID, REVISION


def wilson(wins, n):
    z = 1.96
    center = wins + z * z / 2
    radius = z * sqrt(wins * (1 - wins / n) + z * z / 4)
    return [round((center + sign * radius) / (n + z * z), 4) for sign in (-1, 1)]


def report():
    raw = (ROOT / "validation.json").read_bytes()
    selected = select(raw)
    final = json.loads((ROOT / "held-out.json").read_text())
    validate(final, "held_out")
    if (
        selected != json.loads((ROOT / "selection.json").read_text())
        or selected != final["settings"]["selection"]
    ):
        raise ValueError("Selection changed")
    for dataset in (json.loads(raw), final):
        settings = dataset["settings"]
        if (
            settings["model"],
            settings["revision"],
            settings["dataset"],
            settings["script"],
        ) != (
            MODEL_ID,
            REVISION,
            SHA256,
            sha256((ROOT / "final.py").read_bytes()).hexdigest(),
        ):
            raise ValueError("Experiment provenance changed")
    runs = final["runs"]
    graded = [
        r for r in runs if r["answers"]["first"]["status"] != "ungraded_reference_limit"
    ]
    baseline = score(runs, "manual")[1]
    results = {}
    for policy in ("manual", "direct", "fresh"):
        counts, passed = score(runs, policy)
        results[policy] = {
            **counts,
            "tokens": counts["inputs"] + counts["outputs"],
            "wilson95": wilson(sum(passed), len(graded)),
            "possible_solves": [sum(passed), sum(passed) + len(runs) - len(graded)],
            "gains_vs_manual": [
                r["task_id"]
                for r, a, b in zip(graded, passed, baseline, strict=True)
                if a and not b
            ],
            "losses_vs_manual": [
                r["task_id"]
                for r, a, b in zip(graded, passed, baseline, strict=True)
                if b and not a
            ],
        }
    search = json.loads((ROOT / "comparison.json").read_text())
    costs = {
        key: {
            "policies": len(search[key]["order"]),
            "tokens": search[key]["inputs"] + search[key]["outputs"],
            "checks": search[key]["checks"],
        }
        for key in ("hillclimb", "exhaustive", "prefix")
    }
    return {
        "selected": selected["winner"],
        "tasks": len(runs),
        "graded": len(graded),
        "held_out": results,
        "development_search": costs,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
