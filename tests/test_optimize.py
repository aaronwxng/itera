from operator import eq
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import pytest

from itera import Example, optimize


def test_routing_example(capsys):
    path = Path(__file__).parents[1] / "examples" / "routing.py"
    result = run_path(str(path), run_name="__main__")["result"]
    assert result.scores == {0.4: 0.75, 0.6: 1.0, 0.8: 0.75}
    assert result.best_config == 0.6 and result.best_score == 1
    assert result.stop == "exhausted"
    assert "100%" in capsys.readouterr().out


def test_inputs_only_and_budget():
    seen = []

    def agent(value, config):
        seen.append((value, config))
        return value * config

    result = optimize(
        agent=agent,
        benchmark=(Example(n, 3 * n) for n in (1, 2)),
        evaluator=lambda output, label: -abs(output - label),
        search_space=iter([1, 2, 3]),
        budget=2,
    )
    assert seen == [(1, 1), (2, 1), (1, 2), (2, 2)]
    assert result.scores == {1: -3, 2: -1.5}
    assert result.best_config == 2 and result.stop == "budget"


def test_neighbors_reuse_scores_and_keep_first_tie():
    agent = Mock(side_effect=lambda _, config: config)
    result = optimize(
        agent=agent,
        benchmark=[Example("x", 1)],
        evaluator=lambda a, b: a >= b,
        search_space=[0, 1, 2],
        budget=3,
        neighbors=lambda c: [1] if c == 0 else [0, 2],
    )
    assert result.best_config == 1 and result.stop == "local_optimum"
    assert agent.call_count == 3
    assert result.decisions[-1].reason == "tie"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"benchmark": []},
        {"search_space": []},
        {"search_space": [0, 0]},
        {"budget": 0},
        {"budget": True},
        {"neighbors": lambda _: [42]},
        *[
            {"evaluator": lambda a, b, v=v: v}
            for v in (float("nan"), float("inf"), "ok")
        ],
    ],
)
def test_invalid_experiment(kwargs):
    options = {
        "agent": lambda x, c: x,
        "benchmark": [Example(1, 1)],
        "evaluator": eq,
        "search_space": [0],
        "budget": 1,
    }
    with pytest.raises(ValueError):
        optimize(**(options | kwargs))


def test_agent_errors_abort():
    with pytest.raises(RuntimeError, match="offline"):
        optimize(
            agent=Mock(side_effect=RuntimeError("offline")),
            benchmark=[Example(1, 1)],
            evaluator=eq,
            search_space=[0],
            budget=1,
        )
