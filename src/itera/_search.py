"""Shared search mechanics. The caller defines the score and its ordering."""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision[C]:
    incumbent: C
    candidate: C
    accepted: bool
    reason: str


@dataclass
class SearchResult[C, S]:
    winner: C
    scores: dict[C, S]
    decisions: list[Decision[C]]
    stop: str

    @property
    def best_config(self) -> C:
        return self.winner

    @property
    def best_score(self) -> S:
        return self.scores[self.winner]


def search[C: Hashable, S](
    candidates: tuple[C, ...],
    evaluate: Callable[[C], S],
    compare: Callable[[S, S], tuple[bool, str]],
    budget: int,
    neighbors: Callable[[C], Iterable[C]] | None = None,
) -> SearchResult[C, S]:
    """Scan in order or restart at each strict improvement when given neighbors."""
    if type(budget) is not int or budget < 1:
        raise ValueError("Budget must include at least the starting candidate")
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Expected a nonempty search space of distinct configurations")
    allowed = set(candidates)
    current = candidates[0]
    scores = {current: evaluate(current)}
    decisions = []
    while True:
        options = neighbors(current) if neighbors is not None else candidates[1:]
        for candidate in options:
            if candidate not in allowed:
                raise ValueError("Neighbor outside the search space")
            if candidate not in scores:
                if len(scores) >= budget:
                    return SearchResult(current, scores, decisions, "budget")
                scores[candidate] = evaluate(candidate)
            accepted, reason = compare(scores[candidate], scores[current])
            decisions.append(Decision(current, candidate, accepted, reason))
            if accepted:
                current = candidate
                if neighbors is not None:
                    break
        else:
            return SearchResult(
                current,
                scores,
                decisions,
                "local_optimum" if neighbors is not None else "exhausted",
            )
