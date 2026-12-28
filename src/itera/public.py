"""Extract literal examples from a pinned public prompt, never from a submission."""

import ast
import re

from itera.agent import Check
from itera.grading import execute, matches
from itera.humaneval import Task


def _literal(node):
    value = ast.literal_eval(node)
    if type(value) in (str, int, float, bool, type(None)):
        return value
    if isinstance(value, list) and all(
        type(x) in (int, float, str, bool) for x in value
    ):
        return value
    raise ValueError("Unsupported literal")


def examples(prompt):
    function = ast.parse(prompt).body[-1]
    name = function.name
    lines = (ast.get_docstring(function) or "").splitlines()
    cases = []
    for i, line in enumerate(lines):
        expression = line.strip().removeprefix(">>> ").strip()
        if not expression.startswith(name + "("):
            continue
        try:
            node = ast.parse(
                re.sub(r"\)\s*(?:==>|=>|->)\s*", ") == ", expression, count=1),
                mode="eval",
            ).body
            if (
                isinstance(node, ast.Compare)
                and len(node.ops) == 1
                and isinstance(node.ops[0], ast.Eq)
            ):
                call, expected = node.left, _literal(node.comparators[0])
            elif line.strip().startswith(">>> ") and i + 1 < len(lines):
                call, expected = (
                    node,
                    _literal(ast.parse(lines[i + 1].strip(), mode="eval").body),
                )
            else:
                continue
            if (
                not isinstance(call, ast.Call)
                or not isinstance(call.func, ast.Name)
                or call.func.id != name
                or call.keywords
            ):
                continue
            args = [_literal(a) for a in call.args]
            if len(args) == len(function.args.args):
                cases.append((args, expected))
        except ValueError, SyntaxError:
            continue
    return name, cases


def public_check(task: Task, source: str) -> Check:
    name, cases = examples(task.prompt)
    status, outputs = execute(source, name, [args for args, _ in cases])
    if status != "ok":
        return Check(status, len(cases))
    if not cases:
        return Check("no_examples")
    for (args, expected), actual in zip(cases, outputs, strict=True):
        if not matches(actual, expected, 0):
            return Check(
                "wrong_example",
                len(cases),
                f"{name}({', '.join(map(repr, args))}) should return {expected!r}.",
            )
    return Check("passed", len(cases))
