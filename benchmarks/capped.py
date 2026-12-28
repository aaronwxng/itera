"""Refresh only development responses that could hit the 256-token cap."""

import gzip
import json
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from itera.agent import solve
from itera.baseline import split_tasks
from itera.grading import grade
from itera.humaneval import SHA256, load_tasks
from itera.inference import MODEL_ID, REVISION, MLXInference
from itera.public import public_check
from itera.sandbox import IMAGE, LIMIT, OPTIONS, SECONDS
from itera.search import MANUAL

CAP = replace(MANUAL, attempts=1, verify=False, per_call=256)


def main(archive: Path, local: Path, report: Path):
    tasks = split_tasks(load_tasks(archive))["development"]
    baseline = Path("benchmarks/fence-diagnostic.jsonl")
    header, *direct = map(json.loads, baseline.read_text().splitlines())
    if (
        header["dataset"] != SHA256
        or header["revision"] != REVISION
        or header["model"] != MODEL_ID
        or header["prompt"] != CAP.instruction
        or header["decoding"] != "greedy"
        or header["extraction"] != "diagnostic_single_fence"
        or [r["task_id"] for r in direct] != [t.task_id for t in tasks]
    ):
        raise ValueError("Incompatible baseline")
    metadata = {
        "config": asdict(CAP),
        "baseline_sha256": sha256(baseline.read_bytes()).hexdigest(),
        "model": MODEL_ID,
        "revision": REVISION,
        "dataset": SHA256,
        "decoding": "greedy",
        "image": IMAGE,
        "options": OPTIONS,
        "seconds": SECONDS,
        "output_bytes": LIMIT,
        "files": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in [
                Path("benchmarks/capped.py"),
                Path("uv.lock"),
                *sorted(Path("src/itera").glob("*.py")),
            ]
        },
    }
    model = MLXInference()
    answers = {}
    with local.open("x") as stream:
        for task, row in zip(tasks, direct, strict=True):
            if row["finish_reason"] == "stop" and row["output_tokens"] < CAP.per_call:
                continue
            result = solve(task, model, public_check, CAP)
            answers[task.task_id] = result
            print(
                json.dumps({"task_id": task.task_id, **asdict(result)}),
                file=stream,
                flush=True,
            )
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Archive changed")
    rows = {r["task_id"]: r for r in map(json.loads, gzip.decompress(raw).splitlines())}
    with report.open("x") as out:
        print(json.dumps(metadata), file=out)
        for task_id, result in answers.items():
            generation = asdict(result.turns[0].generation)
            digest = sha256(generation.pop("text").encode()).hexdigest()
            start = perf_counter()
            status = grade(rows[task_id], result.source)
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "status": status,
                        "answer_sha256": digest,
                        "grading_s": perf_counter() - start,
                        **generation,
                    }
                ),
                file=out,
                flush=True,
            )
    print(len(answers), "fresh responses graded")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
