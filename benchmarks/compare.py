"""Compare the same frozen scores in two deterministic search orders."""

import json
from dataclasses import asdict

from replay import ROOT, all_scores

from itera.search import CANDIDATES, SEARCH_BUDGET, exhaustive, hillclimb


def summary(result):
    scores = list(result.scores.values())
    return {
        "order": [CANDIDATES.index(c) for c in result.scores],
        "winner": CANDIDATES.index(result.winner),
        "stop": result.stop,
        "inputs": sum(s.inputs for s in scores),
        "outputs": sum(s.outputs for s in scores),
        "checks": sum(s.checks for s in scores),
        "decisions": [
            {
                "from": CANDIDATES.index(d.incumbent),
                "to": CANDIDATES.index(d.candidate),
                "accepted": d.accepted,
                "reason": d.reason,
            }
            for d in result.decisions
        ],
    }


def incremental_cost():
    _, *rows = map(json.loads, (ROOT / "exhaustive.jsonl").read_text().splitlines())
    generated = [r["turns"][-1]["generation"] for r in rows if r["fresh_revision"]]
    return {
        "model_calls": len(generated),
        "inputs": sum(g["prompt_tokens"] for g in generated),
        "outputs": sum(g["output_tokens"] for g in generated),
        "checks": sum(r["fresh_checks"] for r in rows),
        "grades": sum(r["fresh_grade"] for r in rows),
    }


def compare():
    scores = all_scores()
    full = exhaustive(scores.__getitem__)
    climb = hillclimb(scores.__getitem__)
    prefix = CANDIDATES[:SEARCH_BUDGET]
    best = prefix[0]
    for c in prefix[1:]:
        if scores[c].compare(scores[best])[0]:
            best = c
    return {
        "scores": [asdict(scores[c]) for c in CANDIDATES],
        "hillclimb": summary(climb),
        "exhaustive": summary(full),
        "prefix": {
            "order": list(range(SEARCH_BUDGET)),
            "winner": CANDIDATES.index(best),
            **{
                metric: sum(getattr(scores[c], metric) for c in prefix)
                for metric in ("inputs", "outputs", "checks")
            },
        },
        "incremental_cost": incremental_cost(),
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
