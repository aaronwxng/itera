"""Run a hand-written agent on development prompts. No private grading here."""

import argparse
import json
import platform
import subprocess
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from itera.agent import Config, solve
from itera.baseline import PIPELINE_CHECK_SIZE, split_tasks
from itera.humaneval import SHA256, load_tasks
from itera.inference import MODEL_ID, REVISION, MLXInference
from itera.public import public_check
from itera.sandbox import IMAGE, LIMIT, OPTIONS, SECONDS


def main(archive: Path, trace: Path, pilot: bool):
    config = Config()
    tasks = split_tasks(load_tasks(archive))["development"]
    if pilot:
        tasks = tasks[:PIPELINE_CHECK_SIZE]
    files = [
        Path("benchmarks/manual.py"),
        Path("uv.lock"),
        *sorted(Path("src/itera").glob("*.py")),
    ]
    settings = {
        "mode": "pilot" if pilot else "development",
        "config": asdict(config),
        "model": MODEL_ID,
        "revision": REVISION,
        "dataset": SHA256,
        "decoding": "greedy",
        "extraction": "single_python_fence",
        "platform": platform.platform(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "python": platform.python_version(),
        "versions": {
            k: version(k) for k in ("mlx", "mlx-lm", "transformers", "tokenizers")
        },
        "base_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "files": {str(p): sha256(p.read_bytes()).hexdigest() for p in files},
        "docker": {
            "image": IMAGE,
            "options": OPTIONS,
            "seconds": SECONDS,
            "output_bytes": LIMIT,
        },
    }
    model = MLXInference()
    with trace.open("x") as stream:
        print(json.dumps(settings), file=stream, flush=True)
        for task in tasks:
            try:
                result = solve(task, model, public_check, config)
            except Exception:
                print(
                    json.dumps(
                        {"task_id": task.task_id, "stop": "infrastructure_error"}
                    ),
                    file=stream,
                    flush=True,
                )
                raise
            print(
                json.dumps({"task_id": task.task_id, **asdict(result)}),
                file=stream,
                flush=True,
            )
            print(task.task_id, result.stop, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--pilot", action="store_true")
    main(**vars(parser.parse_args()))
