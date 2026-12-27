"""Generate development answers only. Never evaluate generated code here."""

import json
import platform
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from itera.baseline import (
    MAX_OUTPUT_TOKENS,
    PIPELINE_CHECK_SIZE,
    PROMPT,
    generate_once,
    split_tasks,
)
from itera.humaneval import SHA256, load_tasks
from itera.inference import MODEL_ID, REVISION, MLXInference


def main(archive: Path, output: Path, mode: str):
    tasks = split_tasks(load_tasks(archive))["development"]
    if mode == "check":
        tasks = tasks[:PIPELINE_CHECK_SIZE]
    elif mode != "full":
        raise ValueError("Choose check or full")
    config = {
        "mode": mode,
        "model": MODEL_ID,
        "revision": REVISION,
        "dataset": SHA256,
        "prompt": PROMPT,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "decoding": "greedy",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "versions": {
            k: version(k) for k in ("mlx", "mlx-lm", "transformers", "tokenizers")
        },
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "files": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in [
                Path("benchmarks/generate.py"),
                Path("uv.lock"),
                *sorted(Path("src/itera").glob("*.py")),
            ]
        },
    }
    model = MLXInference()
    with output.open("x") as stream:
        print(json.dumps(config), file=stream, flush=True)
        for i, task in enumerate(tasks, 1):
            generation = generate_once(model, task)
            print(
                json.dumps(dict(task_id=task.task_id, **asdict(generation))),
                file=stream,
                flush=True,
            )
            print(i, task.task_id, generation.output_tokens, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
