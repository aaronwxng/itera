"""Summarize matched sandbox runs without Docker, model weights or private data."""

import json
import sys
from pathlib import Path
from statistics import mean

from itera.profiling import summarize


def compare(path: Path):
    metadata, *runs = map(json.loads, path.read_text().splitlines())
    root = Path(__file__).parent
    ids = json.loads((root / "humaneval-v1.json").read_text())["development"]
    original = json.loads((root / "sandbox-m1.json").read_text())
    if [run["workers"] for run in runs] != [1, 2, 4, 4, 2, 1]:
        raise ValueError("Expected two complete balanced passes")
    for key in ("dataset", "image", "options", "seconds", "output_bytes"):
        if metadata[key] != original["settings"][key]:
            raise ValueError(f"Changed benchmark setting: {key}")
    for run in runs:
        rows = run["rows"]
        if [r["task_id"] for r in rows] != ids or run["mismatches"]:
            raise ValueError("Submission outcomes differ or rows missing")
        if [r["status"] for r in rows] != [r["status"] for r in original["rows"]]:
            raise ValueError("Outcome differs from sequential baseline")
        if run["summary"] != summarize(rows, run["elapsed_s"]):
            raise ValueError("Inconsistent measurements")

    results = {}
    for workers in (1, 2, 4):
        pair = [r for r in runs if r["workers"] == workers]
        elapsed = mean(r["elapsed_s"] for r in pair)
        parent = mean(r["host_cpu_s"] for r in pair)
        results[workers] = {
            "seconds": elapsed,
            "attempts_per_s": len(ids) / elapsed,
            "speedup": results[1]["seconds"] / elapsed if results else 1,
            "mean_p95_s": mean(r["summary"]["total_s"]["p95"] for r in pair),
            "peak_worker_mib": max(
                row["peak_rss_kib"] for r in pair for row in r["rows"]
            )
            / 1024,
            "host_cpu_s": parent,
            "host_core_percent": 100 * parent / elapsed,
            "cli_cpu_s": mean(r["docker_cli_cpu_s"] for r in pair),
        }
    return results


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("scaling-m1.jsonl")
    )
    print(json.dumps(compare(path), indent=2))
