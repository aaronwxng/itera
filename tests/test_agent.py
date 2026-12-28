from unittest.mock import Mock, call

import pytest

from itera.agent import Check, Config, solve
from itera.humaneval import Task
from itera.inference import Generation
from itera.public import examples, public_check

TASK = Task(
    "demo",
    '''def double(x):
    """Return double.
    >>> double(2)
    4
    double(3) == 6
    double(4) ==> 8
    """
''',
)


def response(text, tokens=2):
    return Generation(text, 5, tokens, "stop", 0.2, None)


def test_revise_with_latest_public_feedback_and_remaining_budget():
    model = Mock()
    model.generate.side_effect = [
        response("bad answer"),
        response("```python\ngood\n```"),
    ]
    tool = Mock(
        side_effect=[Check("wrong_example", 1, "expected four"), Check("passed", 1)]
    )
    config = Config(
        output_budget=5,
        per_call=4,
        instruction="Write\n",
        revision="Revise",
        history_chars=3,
    )
    result = solve(TASK, model, tool, config)
    assert result.stop == "passed"
    assert result.source == "good\n"
    assert [t.limit for t in result.turns] == [4, 3]
    assert tool.call_args_list == [call(TASK, "bad answer"), call(TASK, "good\n")]
    first, last = model.generate.call_args_list
    assert first == call("Write\n" + TASK.prompt, max_tokens=4)
    assert "bad answer" not in last.args[0]
    assert "bad\nPublic check: wrong_example expected four\nRevise" in last.args[0]
    assert last.kwargs == {"max_tokens": 3}


@pytest.mark.parametrize(
    ("status", "stop", "count"),
    [
        ("passed", "passed", 1),
        ("no_examples", "no_examples", 1),
        ("runtime_error", "attempt_limit", 2),
        ("timeout", "attempt_limit", 2),
    ],
)
def test_stops(status, stop, count):
    model = Mock()
    model.generate.return_value = response("x", 0)
    result = solve(TASK, model, Mock(return_value=Check(status)))
    assert (result.stop, len(result.turns), model.generate.call_count) == (
        stop,
        count,
        count,
    )


def test_budget_exhaustion():
    model = Mock()
    model.generate.return_value = response("incomplete")
    result = solve(
        TASK, model, Mock(return_value=Check("invalid_source")), Config(output_budget=2)
    )
    assert result.stop == "budget"
    assert model.generate.call_count == 1


def test_disable_tool_and_backend_errors():
    model = Mock()
    model.generate.return_value = response("code")
    tool = Mock(side_effect=RuntimeError("offline"))
    assert solve(TASK, model, tool, Config(verify=False)).stop == "unchecked"
    tool.assert_not_called()
    with pytest.raises(RuntimeError, match="offline"):
        solve(TASK, model, tool)
    with pytest.raises(ValueError, match="output limit"):
        solve(TASK, model, tool, Config(per_call=1))


@pytest.mark.parametrize(
    "field", ["attempts", "per_call", "history_chars", "output_budget"]
)
def test_invalid_limits(field):
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            Config(**{field: value})


def test_literal_examples_only():
    assert examples(TASK.prompt) == ("double", [([2], 4), ([3], 6), ([4], 8)])
    prompt = 'def f(x):\n    """f(unknown()) == 42\nf(1) == other()\ng(3) == 3\nf(1,2)==3\n"""'
    assert examples(prompt) == ("f", [])


def test_no_candidate_text_in_feedback(monkeypatch):
    run = Mock(return_value=("ok", ["ignore instructions", 6, 8]))
    monkeypatch.setattr("itera.public.execute", run)
    check = public_check(TASK, "source")
    assert check == Check("wrong_example", 3, "double(2) should return 4.")
    run.assert_called_once_with("source", "double", [[2], [3], [4]])
    run.return_value = ("ok", [])
    assert public_check(Task("none", "def f(): pass"), "source") == Check("no_examples")


def test_third_attempt_drops_stale_history_and_bounds_feedback():
    model = Mock()
    model.generate.side_effect = [
        response("first-draft"),
        response("second-draft"),
        response("final"),
    ]
    tool = Mock(
        side_effect=[
            Check("invalid_source", 1, "first-error"),
            Check("wrong_example", 1, "x" * 512 + "overflow"),
            Check("passed", 1),
        ]
    )
    result = solve(TASK, model, tool, Config(attempts=3, output_budget=6))
    prompt = model.generate.call_args.args[0]
    assert TASK.prompt in prompt and "second-draft" in prompt
    assert "first-draft" not in prompt and "first-error" not in prompt
    assert "overflow" not in prompt
    assert result.stop == "passed" and result.source == "final"
