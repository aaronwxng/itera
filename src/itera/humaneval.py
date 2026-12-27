"""Public tasks from the full HumanEval+ v0.1.10 release."""

import gzip
import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

RELEASE_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/"
    "v0.1.10/HumanEvalPlus.jsonl.gz"
)
SHA256 = "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"


@dataclass(frozen=True, slots=True)
class Task:
    task_id: str
    prompt: str


def load_tasks(path: Path) -> list[Task]:
    """Verify the archive before decoding. Only pass task.prompt to the model."""
    archive = path.read_bytes()
    if sha256(archive).hexdigest() != SHA256:
        raise ValueError(
            "Expected the full HumanEval+ v0.1.10 archive (SHA-256 mismatch)"
        )

    tasks = []
    with gzip.open(BytesIO(archive), "rt", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            tasks.append(Task(row["task_id"], row["prompt"]))
    return tasks
