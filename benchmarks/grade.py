"""Grade a complete local generation trace. Never publish answers or private inputs."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from itera.baseline import MAX_OUTPUT_TOKENS, PIPELINE_CHECK_SIZE, PROMPT, split_tasks
from itera.batch import MAX_WORKERS, run_batch
from itera.grading import grade, unwrap_fence
from itera.humaneval import SHA256, load_tasks
from itera.inference import MODEL_ID, REVISION
from itera.sandbox import IMAGE, LIMIT, OPTIONS, SECONDS


class GradingError(RuntimeError):
    """An infrastructure failure invalidates the entire run."""


def main(archive, trace, destination, diagnostic, workers=1):
    config, *answers = map(json.loads, trace.read_text().splitlines())
    tasks = split_tasks(load_tasks(archive))["development"]
    if config["mode"] == "check":
        tasks = tasks[:PIPELINE_CHECK_SIZE]
    if (
        config["mode"] not in ("check", "full")
        or config["dataset"] != SHA256
        or config["model"] != MODEL_ID
        or config["revision"] != REVISION
        or config["prompt"] != PROMPT
        or config["max_tokens"] != MAX_OUTPUT_TOKENS
        or config["decoding"] != "greedy"
        or [a["task_id"] for a in answers] != [t.task_id for t in tasks]
    ):
        raise ValueError("Trace does not match the baseline")
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Archive changed")
    rows = {r["task_id"]: r for r in map(json.loads, gzip.decompress(raw).splitlines())}
    config["grader"] = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            [
                "benchmarks/grade.py",
                "src/itera/batch.py",
                "src/itera/grading.py",
                "src/itera/_worker.py",
                "src/itera/sandbox.py",
            ],
        )
    }
    config["docker"] = {
        "image": IMAGE,
        "options": OPTIONS,
        "seconds": SECONDS,
        "output_bytes": LIMIT,
    }
    config["extraction"] = "diagnostic_single_fence" if diagnostic else "raw"
    config["workers"] = workers

    def evaluate(answer):
        task_id = answer["task_id"]
        text = answer.pop("text")
        source = unwrap_fence(text) if diagnostic else text
        start = perf_counter()
        try:
            status = grade(rows[task_id], source)
        except Exception as exc:
            raise GradingError(task_id) from exc
        return {
            **answer,
            "unwrapped": source != text,
            "status": status,
            "grading_s": perf_counter() - start,
            "answer_sha256": sha256(text.encode()).hexdigest(),
        }

    counts = Counter()
    with destination.open("x") as report:
        print(json.dumps(config), file=report, flush=True)
        try:
            results = (
                map(evaluate, answers)
                if workers == 1
                else run_batch(answers, evaluate, workers=workers)
            )
            for answer in results:
                counts[answer["status"]] += 1
                print(json.dumps(answer), file=report, flush=True)
                print(answer["task_id"], answer["status"], flush=True)
        except GradingError as exc:
            print(
                json.dumps({"task_id": str(exc), "status": "infrastructure_error"}),
                file=report,
                flush=True,
            )
            raise
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "trace", "destination"):
        parser.add_argument(field, type=Path)
    parser.add_argument(
        "--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=1
    )
    parser.add_argument("--diagnostic", action="store_true")
    main(**vars(parser.parse_args()))
