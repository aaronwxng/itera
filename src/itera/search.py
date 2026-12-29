"""Deterministic candidates for the first small harness search."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product

from itera.agent import Config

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


@dataclass(frozen=True)
class Decision:
    incumbent: Config
    candidate: Config
    accepted: bool
    reason: str


@dataclass
class SearchResult:
    winner: Config
    scores: dict[Config, Score]
    decisions: list[Decision]
    stop: str


def hillclimb(
    evaluate: Callable[[Config], Score], budget: int = SEARCH_BUDGET
) -> SearchResult:
    """First improvement in mutation order, charging only unseen configurations."""
    if type(budget) is not int or budget < 1:
        raise ValueError("Budget must include at least the starting candidate")
    current = MANUAL
    scores = {current: evaluate(current)}
    decisions = []
    while True:
        for candidate in mutations(current):
            if candidate not in scores:
                if len(scores) >= budget:
                    return SearchResult(current, scores, decisions, "budget")
                scores[candidate] = evaluate(candidate)
            accepted, reason = scores[candidate].compare(scores[current])
            decisions.append(Decision(current, candidate, accepted, reason))
            if accepted:
                current = candidate
                break
        else:
            return SearchResult(current, scores, decisions, "local_optimum")


def exhaustive(evaluate: Callable[[Config], Score]) -> SearchResult:
    """Visit each policy once, keeping the earlier policy on an exact tie."""
    current = CANDIDATES[0]
    scores = {current: evaluate(current)}
    decisions = []
    for candidate in CANDIDATES[1:]:
        scores[candidate] = evaluate(candidate)
        accepted, reason = scores[candidate].compare(scores[current])
        decisions.append(Decision(current, candidate, accepted, reason))
        if accepted:
            current = candidate
    return SearchResult(current, scores, decisions, "exhausted")
