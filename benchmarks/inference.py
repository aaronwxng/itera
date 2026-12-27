"""Print a fixed-prompt, single-process MLX benchmark as JSON."""

import json
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from statistics import median
from time import perf_counter

from itera.inference import MODEL_ID, REVISION, Inference, MLXInference

PROMPT = "Write only a Python function is_palindrome(s: str) -> bool that checks whether s equals its reverse. No explanation."
MAX_TOKENS = 96


def measure(model: Inference) -> dict:
    def request():
        result = model.generate(PROMPT, max_tokens=MAX_TOKENS)
        return {**asdict(result), "tokens_per_second": result.tokens_per_second}

    first = request()
    warm = [request() for _ in range(5)]
    return {
        "first": first,
        "warm": warm,
        "warm_medians": {
            field: median(row[field] for row in warm)
            for field in ("latency_s", "tokens_per_second")
        },
    }


def main() -> None:
    start = perf_counter()
    model = MLXInference()
    load_s = perf_counter() - start
    results = measure(model)
    report = {
        "model": MODEL_ID,
        "revision": REVISION,
        "context_limit": model.context_limit,
        "prompt": PROMPT,
        "max_tokens": MAX_TOKENS,
        "decoding": "greedy",
        "python": platform.python_version(),
        "macos": platform.mac_ver()[0],
        "chip": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "versions": {
            name: version(name)
            for name in ("mlx", "mlx-lm", "transformers", "tokenizers")
        },
        "load_s": load_s,
        **results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
