"""Grade final submissions offline and export only hashes, usage and outcomes."""

import gzip
import json
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from itera.agent import Config
from itera.baseline import PIPELINE_CHECK_SIZE, split_tasks
from itera.grading import grade, unwrap_fence
from itera.humaneval import SHA256, load_tasks
from itera.inference import MODEL_ID, REVISION


def main(archive: Path, trace: Path, destination: Path):
    settings, *runs = map(json.loads, trace.read_text().splitlines())
    tasks = split_tasks(load_tasks(archive))["development"]
    if settings["mode"] == "pilot":
        tasks = tasks[:PIPELINE_CHECK_SIZE]
    if (
        settings["mode"] not in ("pilot", "development")
        or settings["config"] != asdict(Config())
        or settings["dataset"] != SHA256
        or settings["model"] != MODEL_ID
        or settings["revision"] != REVISION
        or settings["extraction"] != "single_python_fence"
        or settings["decoding"] != "greedy"
        or [r["task_id"] for r in runs] != [t.task_id for t in tasks]
        or any(not r.get("turns") for r in runs)
    ):
        raise ValueError("Expected a complete manual trace in development order")
    for run in runs:
        remaining = settings["config"]["output_budget"]
        if len(run["turns"]) > settings["config"]["attempts"]:
            raise ValueError("Too many calls")
        for turn in run["turns"]:
            tokens = turn["generation"]["output_tokens"]
            if (
                not 0
                <= tokens
                <= turn["limit"]
                == min(remaining, settings["config"]["per_call"])
            ):
                raise ValueError("Inconsistent token accounting")
            remaining -= tokens
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Archive changed")
    rows = {r["task_id"]: r for r in map(json.loads, gzip.decompress(raw).splitlines())}
    counts = Counter()
    settings["grade_script"] = sha256(Path(__file__).read_bytes()).hexdigest()
    with destination.open("x") as out:
        print(json.dumps(settings), file=out, flush=True)
        for run in runs:
            task_id = run["task_id"]
            source = run["turns"][-1]["generation"]["text"]
            for turn in run["turns"]:
                generation = turn["generation"]
                response = generation.pop("text")
                generation["answer_sha256"] = sha256(response.encode()).hexdigest()
                turn["check"].pop("feedback")
            start = perf_counter()
            try:
                # Only the last answer is eligible, regardless of its public result.
                run["status"] = grade(rows[task_id], unwrap_fence(source))
            except Exception:
                print(
                    json.dumps({"task_id": task_id, "status": "infrastructure_error"}),
                    file=out,
                    flush=True,
                )
                raise
            run["grading_s"] = perf_counter() - start
            counts[run["status"]] += 1
            print(json.dumps(run), file=out, flush=True)
            print(task_id, run["status"], flush=True)
    print(counts)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("archive", "trace", "destination"):
        parser.add_argument(field, type=Path)
    main(**vars(parser.parse_args()))
