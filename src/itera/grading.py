"""Host-side comparison for Itera's HumanEval+ development split."""

import json
import math
from pathlib import Path

from itera.sandbox import run

WORKER = Path(__file__).with_name("_worker.py").read_text()


def execute(source, name, inputs):
    payload = json.dumps([source, name, inputs]).encode()
    status, data = run(WORKER, payload)
    if status != "ok":
        return status, None
    try:
        result = json.loads(data.decode("utf-8"))
    except ValueError, RecursionError:
        return "invalid_output", None
    if result in ("invalid_source", "runtime_error"):
        return result, None
    if type(result) is not list or len(result) != len(inputs):
        return "invalid_output", None
    return "ok", result


def matches(actual, expected, tolerance):
    if type(expected) is float:
        return (
            type(actual) in (int, float)
            and math.isfinite(actual)
            and abs(actual - expected) <= (tolerance or 1e-6) + 1e-7 * abs(expected)
        )
    if type(expected) is list:
        return (
            type(actual) is list
            and len(actual) == len(expected)
            and all(matches(a, e, tolerance) for a, e in zip(actual, expected))
        )
    return actual == expected


def grade(row, source):
    inputs = row["base_input"] + row["plus_input"]
    name = row["entry_point"]
    # Accept any root with sufficiently small residual.
    if name != "find_zero":
        status, expected = execute(
            row["prompt"] + row["canonical_solution"], name, inputs
        )
        if status != "ok":
            raise RuntimeError(f"reference {row['task_id']} failed: {status}")
    status, actual = execute(source, name, inputs)
    if status != "ok":
        return status
    try:
        for i, (args, value) in enumerate(zip(inputs, actual)):
            if name == "find_zero":
                valid = (
                    type(value) in (int, float)
                    and math.isfinite(value)
                    and abs(sum(c * float(value) ** k for k, c in enumerate(args[0])))
                    <= row["atol"]
                )
            else:
                valid = matches(value, expected[i], row["atol"])
            if not valid:
                return "wrong_base" if i < len(row["base_input"]) else "wrong_plus"
    except OverflowError, ValueError, RecursionError:
        return "invalid_output"
    return "passed"


def unwrap_fence(text: str) -> str:
    """Post-hoc diagnostic only. Leave partial or multiple blocks untouched."""
    block = text.strip()
    if (
        block.startswith("```python\n")
        and block.endswith("\n```")
        and block.count("```") == 2
    ):
        return block[len("```python\n") : -3]
    return text
