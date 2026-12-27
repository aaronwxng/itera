import gzip
import json
from dataclasses import asdict
from hashlib import sha256

import pytest

from itera import humaneval


def test_only_public_fields_survive(tmp_path, monkeypatch):
    public = [
        {"task_id": "HumanEval/1", "prompt": "def double(n):\n    "},
        {"task_id": "HumanEval/0", "prompt": "def square(n):\n"},
    ]
    private = {
        "canonical_solution": "private answer",
        "test": "private tests",
        "base_input": [[2]],
        "plus_input": [[3]],
        "future_field": "private metadata",
    }
    lines = "\n".join(json.dumps(row | private) for row in public)
    archive = gzip.compress(lines.encode())
    path = tmp_path / "tasks.gz"
    path.write_bytes(archive)
    monkeypatch.setattr(humaneval, "SHA256", sha256(archive).hexdigest())

    assert [asdict(task) for task in humaneval.load_tasks(path)] == public


def test_rejects_wrong_release_before_decompression(tmp_path):
    path = tmp_path / "tasks.gz"
    path.write_bytes(b"wrong archive")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        humaneval.load_tasks(path)
