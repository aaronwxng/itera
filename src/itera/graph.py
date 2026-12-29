"""Small, bounded coding workflows. Each action follows exactly one edge."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

from itera.agent import Check, Config, revision_prompt
from itera.grading import unwrap_fence
from itera.humaneval import Task
from itera.inference import Generation, Inference


@dataclass(frozen=True)
class Node:
    name: str
    action: str
    target: str
    on_failure: str | None = None


@dataclass(frozen=True)
class Graph:
    """Enter at the first node. 'submit' is the implicit terminal."""

    nodes: tuple[Node, ...]
    max_transitions: int = 8
    plan_tokens: int = 96

    def __post_init__(self):
        for limit in (self.max_transitions, self.plan_tokens):
            if type(limit) is not int or limit < 1:
                raise ValueError("Graph limits must be positive integers")
        if not isinstance(self.nodes, tuple) or not self.nodes:
            raise ValueError("Expected a nonempty tuple of nodes")
        by_name = {node.name: node for node in self.nodes}
        if (
            len(by_name) != len(self.nodes)
            or "submit" in by_name
            or any(not name.strip() for name in by_name)
        ):
            raise ValueError(
                "Node names must be unique, nonempty and distinct from submit"
            )
        entry = self.nodes[0]
        if entry.action not in ("plan", "generate"):
            raise ValueError("Entry must plan or generate")
        pending = [entry]
        seen = set()
        while pending:
            node = pending.pop()
            if node.name in seen:
                continue
            seen.add(node.name)
            if node.action == "verify":
                if node.target != "submit" or not node.on_failure:
                    raise ValueError("Verification requires submit and a failure edge")
                name = node.on_failure
                allowed = ("revise", "generate", "submit")
            else:
                if node.on_failure is not None:
                    raise ValueError("Only verification branches on failure")
                allowed = (
                    ("generate",) if node.action == "plan" else ("verify", "submit")
                )
                name = node.target
            if name == "submit" and "submit" in allowed:
                continue
            if name not in by_name or by_name[name].action not in allowed:
                raise ValueError(f"Invalid edge from {node.name} to {name}")
            pending.append(by_name[name])
        if len(seen) != len(by_name):
            raise ValueError("Unreachable graph nodes")


RETRY = Graph(
    (
        Node("draft", "generate", "check"),
        Node("check", "verify", "submit", "fix"),
        Node("fix", "revise", "check"),
    )
)
PLAN_FIRST = Graph(
    (
        Node("outline", "plan", "draft"),
        Node("draft", "generate", "check"),
        Node("check", "verify", "submit", "submit"),
    )
)


@dataclass(frozen=True)
class Step:
    node: str
    target: str
    generation: Generation | None = None
    limit: int | None = None
    check: Check | None = None
    check_s: float = 0.0


@dataclass(frozen=True)
class GraphResult:
    source: str | None
    stop: str
    steps: tuple[Step, ...]


_DEFAULT = Config()


def run_graph(
    graph: Graph,
    task: Task,
    model: Inference,
    verify: Callable[[Task, str], Check],
    config: Config = _DEFAULT,
) -> GraphResult:
    """Execute trusted actions. Only the injected verifier can run submitted code."""
    nodes = {node.name: node for node in graph.nodes}
    if not config.verify and any(n.action == "verify" for n in graph.nodes):
        raise ValueError("Graph requires verification")
    current = graph.nodes[0].name
    initial = config.instruction + task.prompt
    remaining = config.output_budget
    attempts = 0
    source = None
    check = None
    steps = []
    for _ in range(graph.max_transitions):
        node = nodes[current]
        target = node.target
        if node.action == "verify":
            assert source is not None
            start = perf_counter()
            check = verify(task, source)
            if check.status not in ("passed", "no_examples"):
                target = node.on_failure
            steps.append(
                Step(current, target, check=check, check_s=perf_counter() - start)
            )
            reason = check.status
        else:
            if not remaining:
                return GraphResult(source, "budget", tuple(steps))
            if attempts >= config.attempts:
                return GraphResult(source, "attempt_limit", tuple(steps))
            limit = min(config.per_call, remaining)
            prompt = initial
            if node.action == "plan":
                # Reserve at least one output token for the first submission.
                limit = min(limit, graph.plan_tokens, remaining - 1)
                if limit == 0:
                    return GraphResult(None, "budget", tuple(steps))
                prompt = "Outline a solution without writing code.\n" + task.prompt
            elif node.action == "revise":
                assert source is not None and check is not None
                prompt = revision_prompt(initial, source, check, config)
            answer = model.generate(prompt, max_tokens=limit)
            if (
                type(answer.output_tokens) is not int
                or not 0 <= answer.output_tokens <= limit
            ):
                raise ValueError("Inference backend violated output limit")
            remaining -= answer.output_tokens
            if node.action == "plan":
                initial += f"\nPlan:\n{answer.text[: config.history_chars]}"
            else:
                attempts += 1
                source = unwrap_fence(answer.text)
            steps.append(Step(current, target, answer, limit))
            reason = "unchecked"
        if target == "submit":
            return GraphResult(source, reason, tuple(steps))
        current = target
    return GraphResult(source, "transition_limit", tuple(steps))
