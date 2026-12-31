from operator import eq
from unittest.mock import Mock

import pytest

import itera


def test_order_and_neighbors():
    grid = itera.Grid({"mode": ["brief", "long"], "limit": [1, 2, 3]})
    assert len(grid) == 6
    a, b, c, d, e, f = grid
    assert dict(a) == {"mode": "brief", "limit": 1}
    assert list(grid.neighbors(a)) == [d, b, c]
    assert list(grid.neighbors(f)) == [c, d, e]
    with pytest.raises(TypeError):
        a["limit"] = 5
    with pytest.raises(ValueError):
        list(itera.Grid({"x": [1]}).neighbors(a))


@pytest.mark.parametrize(
    "space",
    [
        {},
        {"x": []},
        {"x": "abc"},
        {"x": [1, True]},
        {"x": [[]]},
        {"x": [float("nan")]},
        {"": [1]},
    ],
)
def test_invalid_grid(space):
    with pytest.raises(ValueError):
        itera.Grid(space)


def test_grid_checkpoint_and_search(tmp_path):
    space = {"bias": [0, 1], "factor": [1, 2]}

    def compute(n, c):
        return n * c["factor"] + c["bias"]

    args = {
        "benchmark": [itera.Example(2, 5)],
        "evaluator": eq,
        "search_space": space,
        "budget": 4,
        "checkpoint": itera.Checkpoint(tmp_path / "run.sqlite3", "grid", "1"),
    }
    result = itera.optimize(agent=compute, **args)
    assert dict(result.best_config) == {"bias": 1, "factor": 2}
    assert itera.optimize(agent=Mock(side_effect=AssertionError), **args) == result
    grid = itera.Grid(space)
    local = itera.optimize(
        agent=compute,
        benchmark=args["benchmark"],
        evaluator=lambda a, b: -abs(a - b),
        search_space=grid,
        neighbors=grid.neighbors,
        budget=4,
    )
    assert local.best_config == result.best_config
