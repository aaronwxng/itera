"""Evaluate trusted Python agents against user-supplied development examples."""

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

from itera._search import SearchResult, search
from itera.checkpoint import Checkpoint, session
from itera.grid import Grid, Scalar


@dataclass(frozen=True)
class Example[I, E]:
    input: I
    expected: E


def _compare(candidate: float, current: float) -> tuple[bool, str]:
    return candidate > current, "tie" if candidate == current else "mean_score"


def optimize[C: Hashable, I, E, O](
    *,
    agent: Callable[[I, C], O],
    benchmark: Iterable[Example[I, E]],
    evaluator: Callable[[O, E], float],
    search_space: Iterable[C] | Mapping[str, Sequence[Scalar]],
    budget: int,
    checkpoint: Checkpoint | None = None,
    neighbors: Callable[[C], Iterable[C]] | None = None,
) -> SearchResult[C, float]:
    """Maximize mean reward over a fixed benchmark. First configuration is the seed.

    By default scan the finite space in order. Supply neighbors for first-improvement
    hillclimbing. Budget counts distinct configurations, including the seed.
    Callbacks run locally with the caller's privileges. Inputs must be read-only.
    """
    cases = tuple(benchmark)
    if not cases:
        raise ValueError("Benchmark cannot be empty")

    def evaluate(config: C) -> float:
        rewards = []
        for index, case in enumerate(cases):
            if store is not None:
                cached = store.get(config, index)
                if cached is not None:
                    rewards.append(cached)
                    continue
            output = agent(case.input, config)
            reward = evaluator(output, case.expected)
            if not isinstance(reward, (int, float)) or not isfinite(reward):
                raise ValueError("Evaluator must return a finite numeric reward")
            if store is not None:
                store.put(config, index, reward)
            rewards.append(reward)
        return fmean(rewards)

    if isinstance(search_space, Mapping):
        search_space = Grid(search_space)
    configs = tuple(search_space)
    with session(checkpoint, cases, configs, budget, neighbors is not None) as store:
        result = search(configs, evaluate, _compare, budget, neighbors)
        if store is not None:
            store.finish(result)
        return result
