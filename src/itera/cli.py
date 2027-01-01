"""Command-line interface for trusted agent adapters."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from hashlib import sha256
from operator import eq
from pathlib import Path
from runpy import run_path

from itera import Checkpoint, Example, Grid, optimize


def main():
    parser = argparse.ArgumentParser(prog="itera")
    command = parser.add_subparsers(required=True).add_parser(
        "optimize", help="search a trusted Python agent"
    )
    command.add_argument(
        "--agent",
        type=Path,
        required=True,
        help="trusted local .py file defining agent(input, settings)",
    )
    command.add_argument("--benchmark", type=Path, required=True)
    command.add_argument("--space", type=Path, required=True)
    command.add_argument("--budget", type=int, required=True)
    command.add_argument("--strategy", choices=["scan", "hillclimb"], default="scan")
    command.add_argument("--db", type=Path)
    command.add_argument("--run-id")
    command.add_argument(
        "--revision", help="version of external dependencies and model"
    )
    args = parser.parse_args()
    checkpoint = None
    if any((args.db, args.run_id, args.revision)):
        if not all((args.db, args.run_id, args.revision)):
            command.error("provide --db, --run-id and --revision together")
        revision = sha256(args.agent.read_bytes()).hexdigest() + ":" + args.revision
        checkpoint = Checkpoint(args.db, args.run_id, revision)
    if args.budget < 1:
        command.error("budget must be positive")
    try:
        raw = json.loads(args.benchmark.read_text())
        choices = json.loads(args.space.read_text())
        if not isinstance(raw, list) or not raw or not isinstance(choices, dict):
            raise ValueError("expected a nonempty example array and a parameter object")
        examples = [Example(**row) for row in raw]
        grid = Grid(choices)
    except (OSError, TypeError, ValueError) as exc:
        command.error(str(exc))
    with redirect_stdout(sys.stderr):
        module = run_path(str(args.agent))
        agent = module.get("agent")
        evaluator = module.get("evaluator", eq)
        if not callable(agent) or not callable(evaluator):
            command.error("adapter must define callable agent and optional evaluator")
        result = optimize(
            agent=agent,
            benchmark=examples,
            evaluator=evaluator,
            search_space=grid,
            budget=args.budget,
            neighbors=grid.neighbors if args.strategy == "hillclimb" else None,
            checkpoint=checkpoint,
        )
    print(
        json.dumps(
            {
                "strategy": args.strategy,
                "budget": args.budget,
                "examples": len(examples),
                "best_config": dict(result.winner),
                "best_score": result.best_score,
                "stop": result.stop,
                "evaluations": [
                    {"config": dict(k), "score": v} for k, v in result.scores.items()
                ],
                "decisions": [
                    {
                        "from": dict(d.incumbent),
                        "to": dict(d.candidate),
                        "accepted": d.accepted,
                        "reason": d.reason,
                    }
                    for d in result.decisions
                ],
            },
            indent=2,
            allow_nan=False,
        )
    )
