"""Compare initial and development-selected policies on separate synthetic cases."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from itera.inference import MODEL_ID, REVISION

ROOT = Path(__file__).resolve().parents[1] / "examples" / "agents"


def compare(name):
    def run(split, grid, budget):
        command = [
            str(Path(sys.executable).parent / "itera"),
            "optimize",
            "--agent",
            str(ROOT / f"{name}.py"),
            "--benchmark",
            str(ROOT / f"{name}-{split}.json"),
            "--space",
            str(grid),
            "--budget",
            str(budget),
        ]
        return json.loads(subprocess.check_output(command, text=True))

    dev = run("dev", ROOT / f"{name}-grid.json", 4)
    policies = {
        "initial": dev["evaluations"][0]["config"],
        "selected": dev["best_config"],
    }
    evaluation = {}
    with TemporaryDirectory() as directory:
        grid = Path(directory) / "fixed.json"
        for label, policy in policies.items():
            grid.write_text(json.dumps({key: [value] for key, value in policy.items()}))
            result = run("eval", grid, 1)
            evaluation[label] = {
                "config": policy,
                "examples": result["examples"],
                "score": result["best_score"],
            }
    return {
        "sha256": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in sorted(ROOT.glob(name + "*"))
            if p.is_file()
        },
        "development": dev,
        "evaluation": evaluation,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "model": MODEL_ID,
                "revision": REVISION,
                "support": compare("support"),
                "retrieval": compare("retrieval"),
            },
            indent=2,
        )
    )
