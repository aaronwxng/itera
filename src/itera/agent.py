"""A bounded generate/check/revise loop. Only public task data enters here."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

from itera.baseline import MAX_OUTPUT_TOKENS, PROMPT
from itera.grading import unwrap_fence
from itera.humaneval import Task
from itera.inference import Generation, Inference


@dataclass(frozen=True)
class Config:
    instruction: str = PROMPT
    revision: str = "Fix the failed check. Return the complete corrected Python source."
    attempts: int = 2
    output_budget: int = MAX_OUTPUT_TOKENS
    per_call: int = MAX_OUTPUT_TOKENS
    history_chars: int = 3000
    verify: bool = True

    def __post_init__(self):
        for n in (self.attempts, self.output_budget, self.per_call, self.history_chars):
            if type(n) is not int or n < 1:
                raise ValueError("Limits must be positive integers")
        if (
            not self.instruction.strip()
            or not self.revision.strip()
            or type(self.verify) is not bool
        ):
            raise ValueError("Invalid prompt or verification setting")


@dataclass(frozen=True)
class Check:
    status: str
    examples: int = 0
    feedback: str = ""


@dataclass(frozen=True)
class Turn:
    generation: Generation
    limit: int
    check: Check | None
    check_s: float


@dataclass(frozen=True)
class Result:
    turns: tuple[Turn, ...]
    stop: str

    @property
    def source(self):
        return unwrap_fence(self.turns[-1].generation.text)


def revision_prompt(initial: str, source: str, check: Check, config: Config) -> str:
    return (
        f"{initial}\nPrevious submission:\n{source[: config.history_chars]}\n"
        f"Public check: {check.status} {check.feedback[:512]}\n{config.revision}"
    )


def solve(
    task: Task,
    model: Inference,
    verify: Callable[[Task, str], Check],
    config: Config = Config(),
) -> Result:
    """Submit the last response. A public pass does not imply a private pass."""
    initial = config.instruction + task.prompt
    prompt = initial
    turns = []
    remaining = config.output_budget
    while True:
        limit = min(remaining, config.per_call)
        answer = model.generate(prompt, max_tokens=limit)
        if not 0 <= answer.output_tokens <= limit:
            raise ValueError("Inference backend violated output limit")
        remaining -= answer.output_tokens
        source = unwrap_fence(answer.text)
        start = perf_counter()
        check = verify(task, source) if config.verify else None
        turns.append(Turn(answer, limit, check, perf_counter() - start if check else 0))
        if check is None:
            return Result(tuple(turns), "unchecked")
        if check.status in ("passed", "no_examples"):
            return Result(tuple(turns), check.status)
        if not remaining:
            return Result(tuple(turns), "budget")
        if len(turns) >= config.attempts:
            return Result(tuple(turns), "attempt_limit")
        prompt = revision_prompt(initial, source, check, config)
