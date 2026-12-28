from dataclasses import fields, replace
from itertools import product
from unittest.mock import Mock

import pytest

from itera.agent import Check, Config, solve
from itera.humaneval import Task
from itera.inference import Generation
from itera.search import CANDIDATES, MANUAL, REVISION, Score, mutations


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
