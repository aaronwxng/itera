from dataclasses import replace
from unittest.mock import Mock

import pytest

from itera.agent import Check, Config, solve
from itera.graph import PLAN_FIRST, RETRY, Graph, Node, run_graph
from itera.humaneval import Task
from itera.inference import Generation

TASK = Task("fixture", "def f(): pass")


def answer(text, tokens=2):
    return Generation(text, 10, tokens, "stop", 0.1, None)


@pytest.mark.parametrize(
    "statuses,config",
    [
        (["passed"], Config()),
        (["no_examples"], Config()),
        (["wrong_example", "passed"], Config()),
        (["runtime_error", "timeout"], Config()),
        (["invalid_source"], Config(output_budget=2)),
    ],
)
def test_retry_matches_linear_agent(statuses, config):
    model, verify = Mock(), Mock()

    def reset():
        model.reset_mock()
        verify.reset_mock()
        model.generate.side_effect = [answer("first"), answer("```python\nfixed\n```")]
        verify.side_effect = [Check(status, 1, "hint") for status in statuses]

    reset()
    original = solve(TASK, model, verify, config)
    prompts = model.generate.call_args_list
    checks = verify.call_args_list
    reset()
    result = run_graph(RETRY, TASK, model, verify, config)
    assert (result.source, result.stop) == (original.source, original.stop)
    assert model.generate.call_args_list == prompts
    assert verify.call_args_list == checks
    assert len(result.steps) == 2 * len(original.turns)


def test_plan_spends_shared_budget_before_drafting():
    model = Mock()
    model.generate.side_effect = [answer("outline", 3), answer("solution", 2)]
    verify = Mock(return_value=Check("wrong_example"))
    result = run_graph(
        replace(PLAN_FIRST, plan_tokens=3),
        TASK,
        model,
        verify,
        Config(output_budget=5, attempts=1),
    )
    assert [s.limit for s in result.steps] == [3, 2, None]
    assert "outline" in model.generate.call_args.args[0]
    verify.assert_called_once_with(TASK, "solution")
    assert result.source == "solution" and result.stop == "wrong_example"


def test_transition_bound_on_zero_token_cycle():
    model = Mock()
    model.generate.return_value = answer("draft", 0)
    graph = Graph(
        (Node("draft", "generate", "test"), Node("test", "verify", "submit", "draft")),
        max_transitions=3,
    )
    result = run_graph(
        graph, TASK, model, Mock(return_value=Check("timeout")), Config(attempts=10)
    )
    assert result.stop == "transition_limit"
    assert [(s.node, s.target) for s in result.steps] == [
        ("draft", "test"),
        ("test", "draft"),
        ("draft", "test"),
    ]
    assert model.generate.call_args_list[0] == model.generate.call_args_list[1]


def test_plan_alone_never_becomes_a_submission():
    model = Mock()
    model.generate.return_value = answer("plan", 1)
    result = run_graph(replace(PLAN_FIRST, max_transitions=1), TASK, model, Mock())
    assert result.source is None and result.stop == "transition_limit"
    result = run_graph(PLAN_FIRST, TASK, model, Mock(), Config(output_budget=1))
    assert result.source is None and result.stop == "budget"
    model.generate.assert_called_once()


def test_direct_and_verification_disabled():
    direct = Graph((Node("code", "generate", "submit"),), max_transitions=1)
    model = Mock()
    model.generate.return_value = answer("solution")
    verify = Mock()
    config = Config(verify=False)
    with pytest.raises(ValueError, match="requires verification"):
        run_graph(RETRY, TASK, model, verify, config)
    assert run_graph(direct, TASK, model, verify, config).stop == "unchecked"
    verify.assert_not_called()
    model.generate.assert_called_once()


def test_backend_cannot_overspend():
    model = Mock()
    model.generate.return_value = answer("oops", 513)
    with pytest.raises(ValueError, match="output limit"):
        run_graph(RETRY, TASK, model, Mock())


@pytest.mark.parametrize(
    "nodes",
    [
        (),
        (Node("bad", "unknown", "submit"),),
        (Node("submit", "generate", "submit"),),
        (Node("a", "generate", "missing"),),
        (Node("a", "generate", "a"),),
        (Node("a", "generate", "submit", "other"),),
        (Node("a", "plan", "submit"),),
        (Node("a", "generate", "b"), Node("b", "verify", "submit")),
        (Node("a", "generate", "b"), Node("b", "revise", "submit")),
        (Node("a", "generate", "submit"), Node("b", "generate", "submit")),
        (Node("a", "generate", "submit"), Node("a", "generate", "submit")),
    ],
)
def test_invalid_graph(nodes):
    with pytest.raises(ValueError):
        Graph(nodes)


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5])
def test_invalid_bounds(bad):
    with pytest.raises(ValueError):
        replace(RETRY, max_transitions=bad)
