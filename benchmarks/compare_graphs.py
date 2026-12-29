"""Replay paired graph pilot scores without a model, private data or Docker."""

import json
from dataclasses import asdict
from pathlib import Path

from replay import OUTCOMES, ROOT

from itera.agent import Config
from itera.baseline import PIPELINE_CHECK_SIZE
from itera.graph import RETRY
from itera.graph_search import graph_mutations
from itera.humaneval import SHA256
from itera.inference import MODEL_ID, REVISION
from itera.search import Score


def compare(path: Path):
    header, *runs = map(json.loads, path.read_text().splitlines())
    ids = json.loads((ROOT / "humaneval-v1.json").read_text())["development"][
        :PIPELINE_CHECK_SIZE
    ]
    planned, single = graph_mutations(RETRY)
    planned_single, _ = graph_mutations(single)
    policies = {
        "retry": RETRY,
        "single": single,
        "plan_retry": planned,
        "plan_single": planned_single,
    }
    if (
        header["model"] != MODEL_ID
        or header["revision"] != REVISION
        or header["dataset"] != SHA256
        or header["config"] != asdict(Config())
        or header["decoding"] != "greedy"
        or header["extraction"] != "single_python_fence"
        or header["policies"]
        != json.loads(json.dumps({key: asdict(g) for key, g in policies.items()}))
        or [(r["task_id"], r["policy"]) for r in runs]
        != [(i, p) for i in ids for p in policies]
    ):
        raise ValueError("Expected a complete paired development pilot")
    scores = {}
    for name, graph in policies.items():
        rows = [r for r in runs if r["policy"] == name]
        inputs = outputs = checks = 0
        planning = name.startswith("plan")
        for row in rows:
            calls = row["calls"]
            count = len(row["checks"])
            if (
                row["status"] not in OUTCOMES
                or len(calls) != count + int(planning)
                or not 1 <= count <= (2 if name.endswith("retry") else 1)
            ):
                raise ValueError("Invalid pilot outcome or call count")
            remaining = header["config"]["output_budget"]
            for i, call in enumerate(calls):
                limit = (
                    min(remaining - 1, graph.plan_tokens)
                    if planning and i == 0
                    else remaining
                )
                if not 0 <= call["output_tokens"] <= limit or call["prompt_tokens"] < 0:
                    raise ValueError("Invalid token accounting")
                remaining -= call["output_tokens"]
                inputs += call["prompt_tokens"]
                outputs += call["output_tokens"]
            checks += count
        scores[name] = Score(
            sum(r["status"] == "passed" for r in rows), inputs, outputs, checks
        )
    winners = {}
    for group, prefix in (("linear", ""), ("planned", "plan_")):
        first, second = prefix + "retry", prefix + "single"
        wins, reason = scores[second].compare(scores[first])
        winners[group] = {"policy": second if wins else first, "reason": reason}
    return {"scores": {k: asdict(s) for k, s in scores.items()}, "winners": winners}


if __name__ == "__main__":
    print(json.dumps(compare(ROOT / "graph-pilot.jsonl"), indent=2))
