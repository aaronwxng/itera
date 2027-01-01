import json
import sys
from unittest.mock import Mock

import pytest

from itera import adapt
from itera.cli import main


def test_client_adapter_isolates_cases():
    factory = Mock()
    agent = adapt(factory, method="predict")
    for n in (1, 2):
        agent(n, {"k": 2})
        factory.assert_called_with(k=2)
        factory.return_value.predict.assert_called_with(n)
    assert factory.call_count == 2


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / "agent.py"
    script.write_text(
        "print('loading')\n"
        "def agent(x,c):\n    print('running')\n    return x+c['k']\n"
        "def evaluator(a,b):\n    print('grading')\n    return -abs(a-b)\n"
    )
    (tmp_path / "cases.json").write_text('[{"input":2,"expected":4}]')
    (tmp_path / "grid.json").write_text('{"k":[0,1,2]}')
    argv = [
        "itera",
        "optimize",
        "--agent",
        "agent.py",
        "--benchmark",
        "cases.json",
        "--space",
        "grid.json",
        "--budget",
        "3",
        "--strategy",
        "hillclimb",
        "--db",
        "db.sqlite3",
        "--run-id",
        "test",
        "--revision",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert captured.err.splitlines() == ["loading"] + ["running", "grading"] * 3
    assert report["best_config"] == {"k": 2} and report["best_score"] == 0
    assert len(report["evaluations"]) == 3
    main()
    assert report == json.loads(capsys.readouterr().out)
    script.write_text("def agent(x,c): return x")
    with pytest.raises(ValueError, match="mismatch"):
        main()
    monkeypatch.setattr(sys, "argv", argv[:-2])
    with pytest.raises(SystemExit):
        main()
