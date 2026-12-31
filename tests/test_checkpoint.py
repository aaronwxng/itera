import sqlite3
from contextlib import closing
from dataclasses import replace
from operator import eq

import pytest

from itera import Checkpoint, Example, optimize


@pytest.mark.parametrize("neighbors", [None, lambda i: [1 - i]])
def test_resume_mid_candidate(tmp_path, neighbors):
    cp = Checkpoint(tmp_path / "runs.db", "trial", "v1")
    args = {
        "benchmark": [Example("private", 1), Example("other", 1)],
        "evaluator": eq,
        "search_space": [0, 1],
        "budget": 2,
        "neighbors": neighbors,
    }

    def agent(value, config):
        if value == "other" and config == 1:
            raise RuntimeError("interrupted")
        return config

    with pytest.raises(RuntimeError):
        optimize(**args, agent=agent, checkpoint=cp)
    calls = []

    def resume(value, config):
        calls.append((value, config))
        return config

    actual = optimize(**args, agent=resume, checkpoint=cp)
    assert actual == optimize(**args, agent=lambda _, c: c)
    assert optimize(**args, agent=resume, checkpoint=cp) == actual
    assert calls == [("other", 1)]
    assert b"private" not in cp.path.read_bytes()
    with closing(sqlite3.connect(cp.path)) as db:
        assert db.execute("SELECT count(*) FROM rewards").fetchone() == (4,)
        assert db.execute("SELECT winner, stop FROM runs").fetchone() == (
            1,
            actual.stop,
        )
    for change in (
        {"budget": 1},
        {"search_space": [1, 0]},
        {"benchmark": [Example("different", 1)]},
        {"checkpoint": replace(cp, revision="v2")},
    ):
        with pytest.raises(ValueError, match="mismatch"):
            optimize(**({**args, "checkpoint": cp} | change), agent=resume)
