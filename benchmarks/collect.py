"""Run remaining policies using frozen first responses. No private grades in solve."""

import json
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from itera.agent import solve
from itera.baseline import split_tasks
from itera.humaneval import load_tasks
from itera.inference import Generation, MLXInference
from itera.public import public_check
from itera.search import CANDIDATES, MANUAL

ROOT = Path(__file__).parent


def digest(text):
    return sha256(text.encode()).hexdigest()


def first_answers(folder):
    header, *manual = map(
        json.loads, (folder / "manual.jsonl").read_text().splitlines()
    )
    short = list(map(json.loads, (folder / "capped.jsonl").read_text().splitlines()))
    if header["config"] != asdict(MANUAL):
        raise ValueError("Expected default manual run")
    answers = {}
    for name, records in (("manual", manual), ("capped", short)):
        _, *published = map(
            json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines()
        )
        for row, saved in zip(records, published, strict=True):
            turn = row["turns"][0]
            response = turn["generation"]
            expected = saved["turns"][0]["generation"] if name == "manual" else saved
            if (
                row["task_id"] != saved["task_id"]
                or digest(response["text"]) != expected["answer_sha256"]
                or any(
                    response[k] != expected[k]
                    for k in ("prompt_tokens", "output_tokens", "finish_reason")
                )
            ):
                raise ValueError("First response differs from frozen experiment")
            answers[row["task_id"], turn["limit"]] = Generation(**response)
    return answers


class ReuseFirst:
    def __init__(self, model, first, cache):
        self.model = model
        self.first = first
        self.cache = cache
        self.fresh = False

    def generate(self, prompt, *, max_tokens):
        if self.first is not None:
            first, self.first = self.first, None
            return first
        key = (prompt, max_tokens)
        if key not in self.cache:
            self.cache[key] = self.model.generate(prompt, max_tokens=max_tokens)
            self.fresh = True
        return self.cache[key]


def main(folder, destination):
    tasks = split_tasks(load_tasks(folder / "tasks.gz"))["development"]
    answers = first_answers(folder)
    model = MLXInference()
    with destination.open("x") as out:
        for task in tasks:
            checks = {}
            revisions = {}

            def verify(current, source, cache=checks):
                if source not in cache:
                    cache[source] = public_check(current, source)
                return cache[source]

            for i, config in enumerate(CANDIDATES):
                if (
                    config == MANUAL
                    or not config.verify
                    or (config.attempts == 1 and config.per_call == 512)
                ):
                    continue
                first = answers.get(
                    (task.task_id, config.per_call), answers[task.task_id, 512]
                )
                if (
                    config.per_call == 256
                    and (task.task_id, 256) not in answers
                    and (first.output_tokens >= 256 or first.finish_reason != "stop")
                ):
                    raise ValueError("Missing capped generation")
                backend = ReuseFirst(model, first, revisions)
                before = len(checks)
                result = solve(task, backend, verify, config)
                print(
                    json.dumps(
                        {
                            "task_id": task.task_id,
                            "index": i,
                            "fresh_revision": backend.fresh,
                            "fresh_checks": len(checks) - before,
                            **asdict(result),
                        }
                    ),
                    file=out,
                    flush=True,
                )
            print(task.task_id, len(revisions), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
