"""Opt in on a local Docker engine with the pinned image already pulled."""

import os
import subprocess

import pytest

from itera.sandbox import run

pytestmark = pytest.mark.skipif(
    os.getenv("ITERA_DOCKER") != "1", reason="requires Docker"
)


def test_boundary(monkeypatch):
    monkeypatch.setenv("ITERA_SECRET", "must stay on host")
    status, data = run(
        """
import os, socket, pathlib
def read(name):
    return pathlib.Path('/sys/fs/cgroup',name).read_text().strip()
assert os.getuid()==65534
assert os.statvfs('/').f_flag & os.ST_RDONLY
assert 'ITERA_SECRET' not in os.environ
assert not os.path.exists('/var/run/docker.sock')
assert not os.path.exists('/Users')
# Docker Desktop can expose inactive tunnel interfaces.
for _,name in socket.if_nameindex():
    if name!='lo':
        assert not int(pathlib.Path('/sys/class/net',name,'flags').read_text(),16)&1
assert not open('/proc/net/route').read().splitlines()[1:]
import errno
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
    try:
        sock.connect(('192.0.2.1',80))
    except OSError as exc:
        assert exc.errno==errno.ENETUNREACH
    else:
        raise AssertionError('unexpected external route')
status=dict(line.split(':',1) for line in open('/proc/self/status'))
assert int(status['CapEff'],16)==0 and int(status['NoNewPrivs'])==1
assert int(status['Seccomp'])==2
assert read('memory.max')=='268435456' and read('memory.swap.max')=='0'
assert read('pids.max')=='16'
quota,period=read('cpu.max').split()
assert quota==period
print('verified')
""",
        b"",
    )
    assert (status, data) == ("ok", b"verified\n")


def test_limits_and_cleanup():
    def containers():
        return subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", "name=itera-"]
        )

    before = containers()
    assert run("while True: pass", b"", seconds=2)[0] == "timeout"
    assert run("print('x'*5000000)", b"")[0] == "output_limit"
    assert run("raise ValueError", b"")[0] == "runtime_error"
    assert run("bytearray(400*1024**2)", b"")[0] == "resource_or_kill"
    assert containers() == before


def test_grading():
    from itera.grading import grade

    row = {
        "task_id": "demo",
        "prompt": "def f(x):",
        "canonical_solution": " return x+1",
        "entry_point": "f",
        "base_input": [[1]],
        "plus_input": [[2]],
        "atol": 0,
    }
    for answer, status in [
        ("return x+1", "passed"),
        ("return 0", "wrong_base"),
        ("return 2", "wrong_plus"),
        ("raise Exception", "runtime_error"),
        ("return )", "invalid_source"),
        ("return 'passed'", "wrong_base"),
    ]:
        assert grade(row, "def f(x): " + answer) == status


def test_agent_revises_from_public_example():
    from unittest.mock import Mock

    from itera.agent import solve
    from itera.humaneval import Task
    from itera.inference import Generation
    from itera.public import public_check

    task = Task("fixture", 'def f(n):\n    """f(4) == 5"""')
    model = Mock()
    model.generate.side_effect = [
        Generation("def f(n): return n", 10, 6, "stop", 0.1),
        Generation("def f(n): return n + 1", 30, 8, "stop", 0.1),
    ]
    result = solve(task, model, public_check)
    assert result.stop == "passed"
    assert result.turns[0].check.status == "wrong_example"
    assert "f(4) should return 5." in model.generate.call_args.args[0]
    assert result.source == "def f(n): return n + 1"


def test_worker_profile_matches_plain_output():
    import json

    from itera.grading import WORKER
    from itera.sandbox import RunTiming

    payload = json.dumps(["def f(n): return n+1", "f", [[2], [3]]]).encode()
    timing = RunTiming()
    status, data = run(WORKER, payload, timing=timing)
    ready, metrics, answers = data.split(b"\n", 2)
    assert ready == b"ready"
    assert (status, answers) == run(WORKER, payload) == ("ok", b"[3, 4]\n")
    sample = json.loads(metrics)
    assert 0 < timing.first_output_s < timing.total_s
    assert 0 < timing.cleanup_s < timing.total_s
    assert 0 < sample["execution_s"] < timing.total_s
    assert sample["peak_rss_kib"] > 0 and sample["cpu_s"] >= 0
