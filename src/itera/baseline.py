"""Frozen HumanEval+ direct-generation protocol. No candidate execution."""

from hashlib import sha256

from itera.humaneval import Task
from itera.inference import Generation, Inference

MAX_OUTPUT_TOKENS = 512
PIPELINE_CHECK_SIZE = 10
PROMPT = (
    "Implement the following Python function. Return only complete Python source "
    "including required imports and the function signature. Do not use Markdown "
    "or include tests.\n\n"
)


def split_tasks(tasks: list[Task]) -> dict[str, list[Task]]:
    """Require the complete pinned ID set before assigning any tasks."""
    expected = {f"HumanEval/{i}" for i in range(164)}
    if len(tasks) != len(expected) or {task.task_id for task in tasks} != expected:
        raise ValueError("Expected each HumanEval ID from 0 through 163 exactly once")

    ordered = sorted(
        tasks, key=lambda task: sha256(f"itera-v1/{task.task_id}".encode()).digest()
    )
    return {
        "development": ordered[:100],
        "validation": ordered[100:132],
        "held_out": ordered[132:],
    }


def generate_once(model: Inference, task: Task) -> Generation:
    """Keep the raw response and usage, including on a length cutoff."""
    return model.generate(PROMPT + task.prompt, max_tokens=MAX_OUTPUT_TOKENS)
