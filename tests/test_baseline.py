import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from itera.baseline import PIPELINE_CHECK_SIZE, generate_once, split_tasks
from itera.humaneval import Task
from itera.inference import Generation, Inference

TASKS = [Task(f"HumanEval/{i}", "stub") for i in range(164)]


def test_frozen_split():
    path = Path(__file__).parents[1] / "benchmarks/humaneval-v1.json"
    saved = json.loads(path.read_text())
    parts = split_tasks(TASKS)
    assert parts == split_tasks(TASKS[::-1])
    assert {k: [t.task_id for t in v] for k, v in parts.items()} == saved
    assert {k: len(v) for k, v in parts.items()} == {
        "development": 100,
        "validation": 32,
        "held_out": 32,
    }
    assert {t for group in parts.values() for t in group} == set(TASKS)
    assert PIPELINE_CHECK_SIZE == 10


@pytest.mark.parametrize(
    "tasks", [TASKS[:-1], TASKS[:-1] + TASKS[:1], TASKS[1:] + [Task("other", "")]]
)
def test_invalid_ids(tasks):
    with pytest.raises(ValueError, match="exactly once"):
        split_tasks(tasks)


def test_one_attempt_even_on_cutoff():
    model = Mock(spec=Inference)
    response = Generation("def unfinished(", 48, 512, "length", 2.0, None)
    model.generate.return_value = response
    task = Task("HumanEval/0", "def f():\n    ")
    assert generate_once(model, task) is response
    model.generate.assert_called_once()
    (prompt,) = model.generate.call_args.args
    assert prompt.endswith(task.prompt)
    assert task.task_id not in prompt
    assert model.generate.call_args.kwargs == {"max_tokens": 512}
