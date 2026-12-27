"""Grade a complete local generation trace. Never publish answers or private inputs."""

import argparse
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from itera.baseline import MAX_OUTPUT_TOKENS, PIPELINE_CHECK_SIZE, PROMPT, split_tasks
from itera.grading import grade, unwrap_fence
from itera.humaneval import SHA256, load_tasks
from itera.inference import MODEL_ID, REVISION
from itera.sandbox import IMAGE, LIMIT, OPTIONS, SECONDS


def main(archive, trace, destination, diagnostic):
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
    counts = Counter()
    with destination.open("x") as report:
        print(json.dumps(config), file=report, flush=True)
        for answer in answers:
            task_id = answer["task_id"]
            text = answer.pop("text")
            source = unwrap_fence(text) if diagnostic else text
            answer["unwrapped"] = source != text
            start = perf_counter()
            try:
                status = grade(rows[task_id], source)
            except Exception:
                print(
                    json.dumps({"task_id": task_id, "status": "infrastructure_error"}),
                    file=report,
                    flush=True,
                )
                raise
            counts[status] += 1
            answer.update(
                status=status,
                grading_s=perf_counter() - start,
                answer_sha256=sha256(text.encode()).hexdigest(),
            )
            print(json.dumps(answer), file=report, flush=True)
            print(task_id, status, flush=True)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "trace", "destination"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--diagnostic", action="store_true")
    main(**vars(parser.parse_args()))
