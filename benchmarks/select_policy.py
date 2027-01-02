"""Lock validation selection without reading the final split's answers."""

import json
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).parent


def validate(data, split):
    ids = json.loads((ROOT / "humaneval-v1.json").read_text())[split]
    if (
        data["settings"]["split"] != split
        or [r["task_id"] for r in data["runs"]] != ids
    ):
        raise ValueError("Expected complete ordered split")
    for run in data["runs"]:
        answers = run["answers"]
        first = answers["first"]
        remaining = 512 - first["generation"]["output_tokens"]
        retry = remaining > 0 and first["check"]["status"] not in (
            "passed",
            "no_examples",
        )
        expected = {"first"}
        if retry:
            expected.add("revision")
            if split == "held_out":
                expected.add("fresh")
        exempt = split == "validation" and run["task_id"] == "HumanEval/130"
        if exempt and retry:
            raise ValueError("Ungraded submissions must be identical")
        exempt |= split == "held_out" and run["task_id"] == "HumanEval/100"
        if set(answers) != expected:
            raise ValueError("Unexpected retry schedule")
        for key, turn in answers.items():
            limit = 512 if key == "first" else remaining
            if (
                turn["limit"] != limit
                or not 0 <= turn["generation"]["output_tokens"] <= limit
                or turn["status"] == "infrastructure_error"
                or (turn["status"] == "ungraded_reference_limit") != exempt
            ):
                raise ValueError("Invalid turn")


def score(runs, policy):
    outcomes = []
    inputs = outputs = checks = 0
    for run in runs:
        answers = run["answers"]
        turns = [answers["first"]]
        retry = {"manual": "revision", "fresh": "fresh"}.get(policy)
        if retry in answers:
            turns.append(answers[retry])
        for turn in turns:
            inputs += turn["generation"]["prompt_tokens"]
            outputs += turn["generation"]["output_tokens"]
            checks += int(policy != "direct")
        if turns[-1]["status"] == "ungraded_reference_limit":
            continue
        outcomes.append(turns[-1]["status"] == "passed")
    return {
        "solved": sum(outcomes),
        "inputs": inputs,
        "outputs": outputs,
        "checks": checks,
    }, outcomes


def select(raw):
    data = json.loads(raw)
    validate(data, "validation")
    scores = {k: score(data["runs"], k)[0] for k in ("direct", "manual")}

    def rank(k):
        s = scores[k]
        return -s["solved"], s["inputs"] + s["outputs"], k != "direct"

    return {
        "graded": len(score(data["runs"], "direct")[1]),
        "winner": min(scores, key=rank),
        "scores": scores,
        "validation_sha256": sha256(raw).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(select((ROOT / "validation.json").read_bytes()), indent=2))
