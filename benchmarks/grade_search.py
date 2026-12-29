"""Grade a complete private trace, publishing only measurements and hashes."""

import gzip
import json
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from replay import ROOT, recorded_scores

from itera.grading import grade, unwrap_fence
from itera.humaneval import SHA256
from itera.search import CANDIDATES


def main(archive, trace, report):
    known = recorded_scores()
    ids = json.loads((ROOT / "humaneval-v1.json").read_text())["development"]
    indices = [i for i, c in enumerate(CANDIDATES) if c not in known]
    runs = list(map(json.loads, trace.read_text().splitlines()))
    if [(r["task_id"], r["index"]) for r in runs] != [
        (t, i) for t in ids for i in indices
    ]:
        raise ValueError("Incomplete development trace")
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Dataset mismatch")
    tasks = {
        r["task_id"]: r for r in map(json.loads, gzip.decompress(raw).splitlines())
    }
    cache = {}
    for name in ("manual", "fence-diagnostic", "capped"):
        _, *rows = map(json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines())
        for row in rows:
            final = row["turns"][-1]["generation"] if name == "manual" else row
            cache[row["task_id"], final["answer_sha256"]] = row["status"]
    files = [
        ROOT / "collect.py",
        ROOT / "grade_search.py",
        Path("uv.lock"),
        *sorted(Path("src/itera").glob("*.py")),
    ]
    settings = {
        "dataset": SHA256,
        "candidates": list(map(asdict, CANDIDATES)),
        "files": {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
    }
    with report.open("x") as stream:
        print(json.dumps(settings), file=stream, flush=True)
        for run in runs:
            task_id = run["task_id"]
            turns = run["turns"]
            source = turns[-1]["generation"]["text"]
            for turn in turns:
                g = turn["generation"]
                g["answer_sha256"] = sha256(g.pop("text").encode()).hexdigest()
                turn["check"].pop("feedback")
            key = task_id, turns[-1]["generation"]["answer_sha256"]
            run["fresh_grade"] = key not in cache
            if key not in cache:
                start = perf_counter()
                cache[key] = grade(tasks[task_id], unwrap_fence(source))
                run["grading_s"] = perf_counter() - start
            run["status"] = cache[key]
            print(json.dumps(run), file=stream, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
