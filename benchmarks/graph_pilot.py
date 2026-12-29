"""Paired ten-task pilot. Finish all generation before opening private grades."""

import gzip
import json
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from itera.agent import Config, solve
from itera.baseline import PIPELINE_CHECK_SIZE, split_tasks
from itera.grading import grade
from itera.graph import RETRY, run_graph
from itera.graph_search import graph_mutations
from itera.humaneval import SHA256, load_tasks
from itera.inference import MODEL_ID, REVISION, MLXInference
from itera.public import public_check
from itera.sandbox import IMAGE, LIMIT, OPTIONS, SECONDS


def main(archive: Path, private: Path, report: Path):
    tasks = split_tasks(load_tasks(archive))["development"][:PIPELINE_CHECK_SIZE]
    planned_retry, single = graph_mutations(RETRY)
    planned_single, _ = graph_mutations(single)
    policies = {
        "retry": RETRY,
        "single": single,
        "plan_retry": planned_retry,
        "plan_single": planned_single,
    }
    settings = {
        "model": MODEL_ID,
        "revision": REVISION,
        "dataset": SHA256,
        "decoding": "greedy",
        "extraction": "single_python_fence",
        "config": asdict(Config()),
        "policies": {k: asdict(g) for k, g in policies.items()},
        "docker": {
            "image": IMAGE,
            "options": OPTIONS,
            "seconds": SECONDS,
            "output_bytes": LIMIT,
        },
        "files": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path("uv.lock"),
                *sorted(Path("src/itera").glob("*.py")),
            ]
        },
    }
    model = MLXInference()
    submissions = []
    with private.open("x") as stream:
        for task in tasks:
            for name, graph in policies.items():
                config = Config(attempts=2 if name.endswith("retry") else 1)
                if name.startswith("plan"):
                    result = run_graph(graph, task, model, public_check, config)
                    calls = [s.generation for s in result.steps if s.generation]
                    checks = [s.check for s in result.steps if s.check]
                else:
                    result = solve(task, model, public_check, config)
                    calls = [t.generation for t in result.turns]
                    checks = [t.check for t in result.turns]
                if result.source is None:
                    raise RuntimeError("No submission")
                print(
                    json.dumps(
                        {"task_id": task.task_id, "policy": name, **asdict(result)}
                    ),
                    file=stream,
                    flush=True,
                )
                usage = []
                for call in calls:
                    metrics = asdict(call)
                    metrics["answer_sha256"] = sha256(
                        metrics.pop("text").encode()
                    ).hexdigest()
                    usage.append(metrics)
                row = {
                    "task_id": task.task_id,
                    "policy": name,
                    "stop": result.stop,
                    "calls": usage,
                    "checks": [c.status for c in checks],
                }
                submissions.append((row, result.source))
                print(task.task_id, name, result.stop, flush=True)
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Archive changed")
    rows = {r["task_id"]: r for r in map(json.loads, gzip.decompress(raw).splitlines())}
    with report.open("x") as out:
        print(json.dumps(settings), file=out)
        for row, source in submissions:
            start = perf_counter()
            row["status"] = grade(rows[row["task_id"]], source)
            row["grading_s"] = perf_counter() - start
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
