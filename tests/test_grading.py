import pytest

from itera import grading


def test_unwrap_only_one_complete_python_block():
    code = "def f(): return 1\n"
    block = "```python\n" + code + "```"
    assert grading.unwrap_fence(block) == code
    for other in (code, block[:-3], block + "\n" + block, "Explanation\n" + block):
        assert grading.unwrap_fence(other) == other


@pytest.mark.parametrize("result", [b"passed", b"[]", b"{}", b"[1,2]", b"\xff"])
def test_untrusted_output(monkeypatch, result):
    monkeypatch.setattr(grading, "run", lambda *_: ("ok", result))
    assert grading.execute("", "f", [[1]]) == ("invalid_output", None)


def test_numeric_tolerance():
    assert grading.matches([1.0000001], [1.0], 0)
    assert not grading.matches([1.1], [1.0], 0)
    assert not grading.matches(float("inf"), 1.0, 0)
    assert not grading.matches([1.0, 2.0], [1.0], 0)


def test_polynomial_accepts_either_root(monkeypatch):
    row = {
        "entry_point": "find_zero",
        "base_input": [[[-1, 0, 1]]],
        "plus_input": [],
        "atol": 1e-4,
    }
    for root, status in [
        (1, "passed"),
        (-1, "passed"),
        (2, "wrong_base"),
        ("x", "wrong_base"),
    ]:
        monkeypatch.setattr(grading, "execute", lambda *_, value=root: ("ok", [value]))
        assert grading.grade(row, "") == status


def test_reference_failure_is_not_candidate_failure(monkeypatch):
    row = {
        "entry_point": "f",
        "base_input": [[1]],
        "plus_input": [],
        "atol": 0,
        "prompt": "",
        "canonical_solution": "",
        "task_id": "demo",
    }
    monkeypatch.setattr(grading, "execute", lambda *_: ("timeout", None))
    with pytest.raises(RuntimeError, match="reference demo failed"):
        grading.grade(row, "")
