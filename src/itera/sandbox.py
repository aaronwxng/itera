"""Run one Python process in a disposable local Linux container."""

import os
import selectors
import subprocess
import tempfile
import time
import uuid

IMAGE = "python@sha256:1a3c6dbfd2173971abba880c3cc2ec4643690901f6ad6742d0827bae6cefc925"
LIMIT = 4 * 1024 * 1024
SECONDS = 12
OPTIONS = [
    "--pull=never",
    "--network=none",
    "--read-only",
    "--user=65534:65534",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--memory=256m",
    "--memory-swap=256m",
    "--cpus=1",
    "--pids-limit=16",
    "--ipc=none",
    "--ulimit=nofile=64:64",
    "--ulimit=core=0",
    "--log-driver=none",
    "--ulimit=cpu=10:10",
]


def run(worker: str, payload: bytes, seconds=SECONDS) -> tuple[str, bytes]:
    name = "itera-" + uuid.uuid4().hex
    command = [
        "docker",
        "run",
        "-i",
        "--name",
        name,
        *OPTIONS,
        IMAGE,
        "python",
        "-I",
        "-B",
        "-c",
        worker,
    ]
    with tempfile.TemporaryFile() as data:
        data.write(payload)
        data.seek(0)
        proc = subprocess.Popen(
            command, stdin=data, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        try:
            return _read(proc, seconds)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            proc.stdout.close()
            subprocess.run(
                ["docker", "rm", "-f", name],
                check=True,
                timeout=10,
                stdout=subprocess.DEVNULL,
            )


def _read(proc, seconds):
    deadline = time.monotonic() + seconds
    output = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        while time.monotonic() < deadline:
            if not selector.select(deadline - time.monotonic()):
                break
            block = os.read(proc.stdout.fileno(), 65536)
            if not block:
                try:
                    code = proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    break
                if code in (125, 126, 127) or code < 0:
                    raise RuntimeError(f"Docker failed with exit {code}")
                if code:
                    return ("resource_or_kill" if code == 137 else "runtime_error"), b""
                return "ok", bytes(output)
            output.extend(block)
            if len(output) > LIMIT:
                return "output_limit", b""
    return "timeout", b""
