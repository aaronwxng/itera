"""Generate a complete split before grading any submissions."""

import gzip
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from itera.agent import Config, solve
from itera.baseline import PROMPT, split_tasks
from itera.grading import grade, unwrap_fence
from itera.humaneval import SHA256, load_tasks
from itera.inference import MODEL_ID, REVISION, MLXInference
from itera.public import public_check
from itera.sandbox import IMAGE

RETRY = "\nSolve independently using a different approach."


def generate(task, model, final):
    turns = asdict(solve(task, model, public_check))["turns"]
    answers = {"first": turns[0]}
    if len(turns) == 2:
        answers["revision"] = turns[1]
        if final:
            limit = turns[1]["limit"]
            gen = model.generate(PROMPT + task.prompt + RETRY, max_tokens=limit)
            answers["fresh"] = {
                "generation": asdict(gen),
                "limit": limit,
                "check": asdict(public_check(task, unwrap_fence(gen.text))),
            }
    return {"task_id": task.task_id, "answers": answers}


def main(archive, split, trace, destination):
    if split not in ("validation", "held_out"):
        raise ValueError(split)
    final = split == "held_out"
    lock = json.loads(Path("benchmarks/selection.json").read_text()) if final else None
    tasks = split_tasks(load_tasks(archive))[split]
    settings = {
        "split": split,
        "selection": lock,
        "model": MODEL_ID,
        "revision": REVISION,
        "dataset": SHA256,
        "image": IMAGE,
        "config": asdict(Config()),
        "retry": RETRY,
        "platform": platform.platform(),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "script": sha256(Path(__file__).read_bytes()).hexdigest(),
        "lock": sha256(Path("uv.lock").read_bytes()).hexdigest(),
    }
    model = MLXInference()
    with trace.open("x") as stream:
        for task in tasks:
            print(json.dumps(generate(task, model, final)), file=stream, flush=True)
            print(task.task_id, flush=True)
    export(archive, trace, destination, settings)


def export(archive, trace, destination, settings):
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Archive changed")
    rows = {r["task_id"]: r for r in map(json.loads, gzip.decompress(raw).splitlines())}
    results = []
    for run in map(json.loads, trace.read_text().splitlines()):
        grades = {}
        for turn in run["answers"].values():
            gen = turn["generation"]
            text = gen.pop("text")
            gen["sha256"] = sha256(text.encode()).hexdigest()
            source = unwrap_fence(text)
            if source not in grades:
                if (
                    settings["split"] == "validation"
                    and run["task_id"] == "HumanEval/130"
                ):
                    if set(run["answers"]) != {"first"}:
                        raise ValueError("Cannot cancel unequal ungraded submissions")
                    grades[source] = "ungraded_reference_limit"
                else:
                    grades[source] = grade(rows[run["task_id"]], source)
            turn["status"] = grades[source]
            turn["check"].pop("feedback")
        results.append(run)
    with destination.open("x") as out:
        json.dump({"settings": settings, "runs": results}, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
