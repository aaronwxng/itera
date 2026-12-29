"""Replay the first hillclimb from development reports without MLX or Docker."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from itera.humaneval import SHA256
from itera.inference import MODEL_ID, REVISION
from itera.search import CANDIDATES, MANUAL, SEARCH_BUDGET, Score, hillclimb

ROOT = Path(__file__).parent
OUTCOMES = {
    "passed",
    "wrong_base",
    "wrong_plus",
    "invalid_source",
    "invalid_output",
    "runtime_error",
    "resource_or_kill",
    "timeout",
    "output_limit",
}


def read(name, expected):
    header, *rows = map(json.loads, (ROOT / name).read_text().splitlines())
    if (
        header["dataset"] != SHA256
        or header["revision"] != REVISION
        or header["model"] != MODEL_ID
        or header["decoding"] != "greedy"
        or [r["task_id"] for r in rows] != expected
        or any(r["status"] not in OUTCOMES for r in rows)
    ):
        raise ValueError(f"Incompatible or incomplete development report: {name}")
    return header, rows


def aggregate(rows, generations, checks, cap):
    inputs = outputs = 0
    for g in generations:
        if (
            any(
                type(g[k]) is not int or g[k] < 0
                for k in ("prompt_tokens", "output_tokens")
            )
            or g["output_tokens"] > cap
        ):
            raise ValueError("Invalid token accounting")
        inputs += g["prompt_tokens"]
        outputs += g["output_tokens"]
    return Score(sum(r["status"] == "passed" for r in rows), inputs, outputs, checks)


def recorded_scores():
    ids = json.loads((ROOT / "humaneval-v1.json").read_text())["development"]
    if len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError("Expected 100 distinct development IDs")
    single = replace(MANUAL, attempts=1)
    direct = replace(single, verify=False)
    capped = replace(direct, per_call=256)
    m, manual = read("manual.jsonl", ids)
    d, baseline = read("fence-diagnostic.jsonl", ids)
    refresh = [
        r["task_id"]
        for r in baseline
        if r["finish_reason"] != "stop" or r["output_tokens"] >= capped.per_call
    ]
    c, updates = read("capped.jsonl", refresh)
    if (
        m["config"] != asdict(MANUAL)
        or m["extraction"] != "single_python_fence"
        or d["extraction"] != "diagnostic_single_fence"
        or d["prompt"] != direct.instruction
        or d["max_tokens"] != direct.per_call
        or c["config"] != asdict(capped)
        or c["baseline_sha256"]
        != sha256((ROOT / "fence-diagnostic.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError("Mismatched protocols")
    calls = []
    for run, row in zip(manual, baseline, strict=True):
        turns = run["turns"]
        if not 1 <= len(turns) <= MANUAL.attempts or any(
            t["check"] is None for t in turns
        ):
            raise ValueError("Missing public checks or invalid attempt count")
        first = turns[0]["generation"]
        if any(
            first[k] != row[k]
            for k in ("answer_sha256", "prompt_tokens", "output_tokens")
        ):
            raise ValueError("Cannot reuse a different first attempt")
        if sum(t["generation"]["output_tokens"] for t in turns) > MANUAL.output_budget:
            raise ValueError("Manual output budget exceeded")
        calls.extend(t["generation"] for t in turns)
    changed = {r["task_id"]: r for r in updates}
    limited = [changed.get(r["task_id"], r) for r in baseline]
    # The single verified policy submits the same answer even after a failed check.
    return {
        MANUAL: aggregate(manual, calls, len(calls), MANUAL.per_call),
        single: aggregate(baseline, baseline, len(ids), single.per_call),
        direct: aggregate(baseline, baseline, 0, direct.per_call),
        capped: aggregate(limited, limited, 0, capped.per_call),
    }


def replay():
    scores = recorded_scores()
    result = hillclimb(scores.__getitem__)
    order = list(result.scores)
    return {
        "budget": SEARCH_BUDGET,
        "evaluations": [
            {"config": asdict(config), "score": asdict(score)}
            for config, score in result.scores.items()
        ],
        "decisions": [
            {
                "from": order.index(d.incumbent),
                "to": order.index(d.candidate),
                "accepted": d.accepted,
                "reason": d.reason,
            }
            for d in result.decisions
        ],
        "winner": order.index(result.winner),
        "stop": result.stop,
    }


def all_scores():
    """Validate the eight extra traces before exposing any score to search."""
    scores = recorded_scores()
    header, *rows = map(
        json.loads, (ROOT / "exhaustive.jsonl").read_text().splitlines()
    )
    ids = json.loads((ROOT / "humaneval-v1.json").read_text())["development"]
    indices = [i for i, c in enumerate(CANDIDATES) if c not in scores]
    if (
        header["dataset"] != SHA256
        or header["candidates"] != list(map(asdict, CANDIDATES))
        or [(r["task_id"], r["index"]) for r in rows]
        != [(t, i) for t in ids for i in indices]
    ):
        raise ValueError("Unexpected exhaustive report configuration or task order")
    first = {}
    for name, cap in [("fence-diagnostic", 512), ("capped", 256)]:
        _, *baseline = map(
            json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines()
        )
        for row in baseline:
            first[row["task_id"], cap] = row
    for i in indices:
        config = CANDIDATES[i]
        runs = [r for r in rows if r["index"] == i]
        calls = []
        for run in runs:
            task = run["task_id"]
            original = first.get((task, config.per_call), first[task, 512])
            turns = run["turns"]
            if run["status"] not in OUTCOMES or not 1 <= len(turns) <= config.attempts:
                raise ValueError("Missing outcome or invalid attempt count")
            if any(
                turns[0]["generation"][k] != original[k]
                for k in ("answer_sha256", "prompt_tokens", "output_tokens")
            ):
                raise ValueError("First response mismatch")
            if len(turns) == 1 and run["status"] != original["status"]:
                raise ValueError("Inconsistent first-response grade")
            remaining = config.output_budget
            for n, turn in enumerate(turns, 1):
                if (
                    turn["limit"] != min(config.per_call, remaining)
                    or not 0 <= turn["generation"]["output_tokens"] <= turn["limit"]
                ):
                    raise ValueError("Invalid attempt budget")
                remaining -= turn["generation"]["output_tokens"]
                status = turn["check"]["status"]
                stop = None
                if status in ("passed", "no_examples"):
                    stop = status
                elif not remaining:
                    stop = "budget"
                elif n == config.attempts:
                    stop = "attempt_limit"
                if stop != (run["stop"] if n == len(turns) else None):
                    raise ValueError("Invalid termination")
                calls.append(turn["generation"])
        scores[config] = aggregate(runs, calls, len(calls), config.per_call)
    return scores


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
