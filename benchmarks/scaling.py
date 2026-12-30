"""Sequential and bounded parallel runs over the same pinned manual submissions."""

import json
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter, process_time

from profile_sandbox import workload

from itera.batch import run_batch
from itera.humaneval import SHA256
from itera.profiling import measure, summarize
from itera.sandbox import IMAGE, LIMIT, OPTIONS, SECONDS


def containers():
    return set(
        subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", "name=itera-"], text=True, timeout=10
        ).split()
    )


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def profile(job):
    task_id, payload = job
    return {"task_id": task_id, **measure(payload, fingerprint=True)}


def main(archive, trace, report):
    jobs = workload(archive, trace)
    baseline = json.loads(Path(__file__).with_name("sandbox-m1.json").read_text())
    expected = [(r["task_id"], r["status"]) for r in baseline["rows"]]
    settings = {
        "image": IMAGE,
        "options": OPTIONS,
        "seconds": SECONDS,
        "output_bytes": LIMIT,
        "dataset": SHA256,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "engine": subprocess.check_output(
            [
                "docker",
                "info",
                "--format",
                "{{.ServerVersion}} {{.NCPU}} {{.MemTotal}}",
            ],
            text=True,
        ).strip(),
    }
    before = containers()
    reference = None
    with report.open("x") as stream:
        if measure(b'["def f(x): return x","f",[[1]]]')["status"] != "returned":
            raise RuntimeError("Warmup failed")
        print(json.dumps(settings), file=stream, flush=True)
        for workers in (1, 2, 4, 4, 2, 1):
            start = perf_counter()
            cpu = process_time()
            children = child_cpu()
            rows = run_batch(jobs, profile, workers=workers)
            elapsed = perf_counter() - start
            host_cpu = process_time() - cpu
            cli_cpu = child_cpu() - children
            if containers() - before:
                raise RuntimeError("Residual Itera containers")
            fingerprints = [
                (r["task_id"], r["status"], r.pop("digest", None)) for r in rows
            ]
            if reference is None:
                reference = fingerprints
            mismatches = [
                t
                for (t, s, d), ref, old in zip(
                    fingerprints, reference, expected, strict=True
                )
                if (t, s) != old or (t, s, d) != ref or d is None
            ]
            summary = summarize(rows, elapsed)
            result = {
                "workers": workers,
                "elapsed_s": elapsed,
                "host_cpu_s": host_cpu,
                "docker_cli_cpu_s": cli_cpu,
                "mismatches": mismatches,
                "summary": summary,
                "rows": rows,
            }
            print(json.dumps(result), file=stream, flush=True)
            print(workers, elapsed, host_cpu, cli_cpu, mismatches, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
