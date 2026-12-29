"""Deterministic candidates for the first small harness search."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product

from itera._search import Decision, SearchResult, search
from itera.agent import Config

__all__ = [
    "CANDIDATES",
    "MANUAL",
    "REVISION",
    "SEARCH_BUDGET",
    "Decision",
    "Score",
    "SearchResult",
    "exhaustive",
    "hillclimb",
    "mutations",
]

MANUAL = Config()
REVISION = (
    "Identify the cause of the failed check before rewriting the function. "
    "Return only the complete corrected Python source."
)


def _candidates() -> tuple[Config, ...]:
    configs = []
    for cap in (512, 256):
        base = replace(MANUAL, per_call=cap)
        # Keep inactive settings canonical so each one-shot policy occurs once.
        single = replace(base, attempts=1)
        configs.extend((replace(single, verify=False), single))
        for prompt, history in product(
            (base.revision, REVISION), (base.history_chars, 512)
        ):
            configs.append(replace(base, revision=prompt, history_chars=history))
    return tuple(configs)


CANDIDATES = _candidates()


def mutations(current: Config) -> tuple[Config, ...]:
    """Return valid single-setting changes in stable candidate order."""
    if current not in CANDIDATES:
        raise ValueError("Configuration outside the search space")
    neighbors = []
    for candidate in CANDIDATES:
        differences = (
            current.attempts != candidate.attempts,
            current.per_call != candidate.per_call,
            current.verify != candidate.verify,
            current.revision != candidate.revision,
            current.history_chars != candidate.history_chars,
        )
        if sum(differences) == 1:
            neighbors.append(candidate)
    return tuple(neighbors)


SEARCH_BUDGET = 4


@dataclass(frozen=True)
class Score:
    solved: int
    inputs: int
    outputs: int
    checks: int

    def __post_init__(self):
        if (
            any(
                type(n) is not int or n < 0
                for n in (self.solved, self.inputs, self.outputs, self.checks)
            )
            or self.solved > 100
        ):
            raise ValueError("Invalid development score")

    def compare(self, incumbent: Score) -> tuple[bool, str]:
        """First unequal component decides. Keep the incumbent on exact ties."""
        if self.solved != incumbent.solved:
            return self.solved > incumbent.solved, "solved"
        tokens = self.inputs + self.outputs
        previous = incumbent.inputs + incumbent.outputs
        if tokens != previous:
            return tokens < previous, "tokens"
        if self.checks != incumbent.checks:
            return self.checks < incumbent.checks, "checks"
        return False, "tie"


def hillclimb(
    evaluate: Callable[[Config], Score], budget: int = SEARCH_BUDGET
) -> SearchResult[Config, Score]:
    """Preserve the manual seed and frozen mutation order."""
    space = (MANUAL, *(c for c in CANDIDATES if c != MANUAL))
    return search(space, evaluate, Score.compare, budget, mutations)


def exhaustive(evaluate: Callable[[Config], Score]) -> SearchResult[Config, Score]:
    return search(CANDIDATES, evaluate, Score.compare, len(CANDIDATES))
