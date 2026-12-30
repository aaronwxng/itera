"""Measure the saved manual submissions sequentially, without invoking MLX."""

import gzip
import json
import platform
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from itera.baseline import split_tasks
from itera.grading import unwrap_fence
from itera.humaneval import SHA256, load_tasks
from itera.profiling import measure, summarize
from itera.sandbox import IMAGE, LIMIT, OPTIONS, SECONDS

ROOT = Path(__file__).parent


def workload(archive, trace):
    ids = [task.task_id for task in split_tasks(load_tasks(archive))["development"]]
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Dataset changed")
    tasks = {
        r["task_id"]: r for r in map(json.loads, gzip.decompress(raw).splitlines())
    }
    _, *runs = map(json.loads, trace.read_text().splitlines())
    _, *saved = map(json.loads, (ROOT / "manual.jsonl").read_text().splitlines())
    batches = []
    for task_id, row, record in zip(ids, runs, saved, strict=True):
        text = row["turns"][-1]["generation"]["text"]
        digest = sha256(text.encode()).hexdigest()
        if (
            task_id != row["task_id"]
            or task_id != record["task_id"]
            or digest != record["turns"][-1]["generation"]["answer_sha256"]
        ):
            raise ValueError("Expected frozen manual development responses")
        task = tasks[task_id]
        batches.append(
            (
                task_id,
                json.dumps(
                    [
                        unwrap_fence(text),
                        task["entry_point"],
                        task["base_input"] + task["plus_input"],
                    ]
                ).encode(),
            )
        )
    return batches


def main(archive, trace, report):
    batches = workload(archive, trace)
    settings = {
        "dataset": SHA256,
        "image": IMAGE,
        "options": OPTIONS,
        "seconds": SECONDS,
        "output_bytes": LIMIT,
        "docker": subprocess.check_output(
            ["docker", "version", "--format", "{{.Server.Version}}"], text=True
        ).strip(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "files": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path("src/itera/profiling.py"),
                Path("src/itera/sandbox.py"),
                Path("src/itera/_worker.py"),
            ]
        },
    }
    with report.open("x") as stream:
        warmup = measure(json.dumps(["def f(x): return x", "f", [[1]]]).encode())
        if warmup["status"] != "returned":
            raise RuntimeError("Sandbox warm-up failed")
        start = perf_counter()
        rows = [
            {"task_id": task_id, **measure(payload)} for task_id, payload in batches
        ]
        elapsed = perf_counter() - start
        summary = summarize(rows, elapsed)
        json.dump(
            {
                "settings": settings,
                "warmup": warmup,
                "elapsed_s": elapsed,
                "summary": summary,
                "rows": rows,
            },
            stream,
            indent=2,
        )
        stream.write("\n")
        print(summary)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
