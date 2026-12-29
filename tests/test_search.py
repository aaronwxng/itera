from dataclasses import fields, replace
from itertools import product
from unittest.mock import Mock

import pytest

from itera.agent import Check, Config, solve
from itera.humaneval import Task
from itera.inference import Generation
from itera.search import (
    CANDIDATES,
    MANUAL,
    REVISION,
    Score,
    exhaustive,
    hillclimb,
    mutations,
)


def test_exact_space_and_inactive_settings():
    assert len(CANDIDATES) == len(set(CANDIDATES)) == 12
    assert MANUAL == Config() and MANUAL in CANDIDATES
    for cap in (256, 512):
        base = replace(MANUAL, per_call=cap)
        for verify in (False, True):
            assert replace(base, attempts=1, verify=verify) in CANDIDATES
        for revision, history in product((MANUAL.revision, REVISION), (512, 3000)):
            assert replace(base, revision=revision, history_chars=history) in CANDIDATES
    for config in CANDIDATES:
        assert config.output_budget == 512
        assert config.instruction == MANUAL.instruction


def test_all_and_only_single_changes_in_stable_order():
    for current in CANDIDATES:
        expected = []
        for other in CANDIDATES:
            changed = [
                field.name
                for field in fields(Config)
                if getattr(current, field.name) != getattr(other, field.name)
            ]
            if len(changed) == 1:
                expected.append(other)
                assert current in mutations(other)
        assert mutations(current) == tuple(expected)


def test_every_candidate_reachable_from_manual():
    seen = {MANUAL}
    pending = [MANUAL]
    while pending:
        for neighbor in mutations(pending.pop()):
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    assert seen == set(CANDIDATES)


@pytest.mark.parametrize(
    "changes",
    [
        {"output_budget": 1024},
        {"attempts": 3},
        {"verify": False},
        {"attempts": 1, "revision": REVISION},
        {"history_chars": 999},
    ],
)
def test_reject_outside_space(changes):
    with pytest.raises(ValueError, match="outside"):
        mutations(replace(MANUAL, **changes))


def test_every_candidate_runs_within_budget_after_failed_checks():
    for config in CANDIDATES:
        model = Mock()
        model.generate.return_value = Generation("x" * 800, 10, 200, "stop", 0.1)
        tool = Mock(return_value=Check("wrong_example"))
        result = solve(Task("fixture", "def f(): pass"), model, tool, config)
        assert len(result.turns) == config.attempts
        assert tool.call_count == (config.attempts if config.verify else 0)
        for i, request in enumerate(model.generate.call_args_list):
            assert request.kwargs["max_tokens"] == min(config.per_call, 512 - 200 * i)
            if i:
                prompt = request.args[0]
                assert prompt.endswith(config.revision)
                assert prompt.count("x" * 512) == 1
                assert ("x" * 800 in prompt) == (config.history_chars == 3000)


def test_objective_prioritizes_solves_then_total_tokens_then_checks():
    current = Score(65, 40, 60, 2)
    for better, reason in [
        (Score(66, 500, 500, 100), "solved"),
        (Score(65, 50, 49, 100), "tokens"),
        (Score(65, 60, 40, 1), "checks"),
    ]:
        assert better.compare(current) == (True, reason)
        assert current.compare(better) == (False, reason)
    assert Score(65, 60, 40, 2).compare(current) == (False, "tie")


def test_first_improvement_and_budget():
    evaluate = Mock(side_effect=[Score(20, 1, 2, 0), Score(21, 1, 2, 0)])
    result = hillclimb(evaluate, budget=2)
    assert result.stop == "budget"
    assert result.winner == mutations(MANUAL)[0]
    assert evaluate.call_count == 2
    assert len(result.decisions) == 1 and result.decisions[0].accepted


def test_plateau_keeps_manual():
    result = hillclimb(lambda _: Score(50, 10, 15, 1), budget=len(CANDIDATES))
    assert result.stop == "local_optimum" and result.winner == MANUAL
    assert list(result.scores) == [MANUAL, *mutations(MANUAL)]
    assert all(not d.accepted and d.reason == "tie" for d in result.decisions)


def test_cache_prevents_repeat_evaluations():
    evaluate = Mock(side_effect=lambda c: Score(50, 10, 15, c.attempts + int(c.verify)))
    result = hillclimb(evaluate, budget=len(CANDIDATES))
    assert result.winner == replace(MANUAL, attempts=1, verify=False)
    assert len(result.decisions) + 1 > len(result.scores) == evaluate.call_count


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
def test_invalid_budget(invalid):
    with pytest.raises(ValueError):
        hillclimb(Mock(), invalid)


def test_invalid_scores_and_failed_evaluation():
    with pytest.raises(ValueError):
        Score(101, 0, 0, 0)
    with pytest.raises(ValueError):
        Score(1, -1, 0, 0)
    with pytest.raises(RuntimeError, match="offline"):
        hillclimb(Mock(side_effect=RuntimeError("offline")))


def test_exhaustive_visits_once_in_order_and_keeps_first_tie():
    evaluate = Mock(return_value=Score(65, 100, 20, 0))
    result = exhaustive(evaluate)
    assert [args.args[0] for args in evaluate.call_args_list] == list(CANDIDATES)
    assert len(result.decisions) == len(CANDIDATES) - 1
    assert all(d.reason == "tie" and not d.accepted for d in result.decisions)
    assert result.winner == CANDIDATES[0]
    assert result.stop == "exhausted"


def test_exhaustive_can_cross_a_plateau():
    target = CANDIDATES[-1]
    assert target not in mutations(MANUAL)

    def evaluate(c):
        return Score(66 if c == target else 65, 100, 20, 0)

    assert hillclimb(evaluate, budget=len(CANDIDATES)).winner == MANUAL
    assert exhaustive(evaluate).winner == target
