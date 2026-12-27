# Itera

**Can a coding agent solve more problems with the same model and the same token budget?**

Itera is an experiment in automatically finding better ways to spend a coding agent’s limited tokens. Local inference runs on Apple silicon. The evaluator, agent runtime and search algorithm are planned.

## The problem

Imagine a coding agent has enough tokens left for one more attempt. Should it start over with a fresh solution, or run the first solution against example tests and use the failures to guide a revision?

Starting over gives the model a chance to try a different algorithm. Revising can fix a specific bug, but feeding test output back to the model consumes tokens that could have gone toward writing code.

The software that makes these decisions is the **agent harness**. It controls what the model sees, which tools it can use and when it stops.

## The idea

Treat harness design as a search problem. Start with a working strategy, change one decision at a time and measure how many development problems each version solves within budget. A change might reserve tokens for a retry or limit how much test output the model sees.

The real test is whether the selected strategy still helps on problems the search never saw.

## Planned architecture

The outer loop searches for a strategy across many problems. The inner loop applies one strategy to a single problem.

```text
  Outer loop
  Propose a change ──► Evaluate on development tasks ──► Keep or discard
         ▲                                                      │
         └──────────────── Repeat within search budget ─────────┘

  Inner loop for each task
  Read problem ──► Generate code ──► Run public checks ──► Submit answer
                         ▲                   │                   │
                         └─ Revise if needed ┘                   ▼
                            and within budget           Independent grader
                                                         (private tests)
```

The evaluator will return development scores to the optimizer. Private grading data will stay outside the agent’s context. Before running generated programs, we’ll verify isolation, resource limits and cleanup with controlled examples.

## The experiment

| Approach | How it produces an answer |
| --- | --- |
| Direct generation | Ask the model for a solution in one call. |
| Handwritten harness | Follow a fixed workflow designed by the developer. |
| Optimized harness | Follow the workflow selected by automated search. |

We’ll keep the model revision and quantization fixed and include a comparison at equal token budgets. Search will use development tasks, with separate validation tasks for choosing among promising strategies. Once the strategies and scoring rules are frozen, we’ll compare them on held-out problems.

We’ll report the fraction of problems solved, input and output tokens, and latency. We’ll account for the cost of searching for a strategy separately from the cost of running it.

## Results so far

On an M1 Pro, the 4-bit Qwen2.5-Coder 1.5B Instruct model took a median of **257 ms to generate 24 output tokens** across five requests after warm-up. All five used the same prompt. Coding accuracy and the effect of harness changes remain unmeasured.

[Reproduce the benchmark](docs/INFERENCE.md) · [Inspect the raw measurements](benchmarks/m1-pro.json)

## Quickstart

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). CI uses uv 0.14.0. The current checks require no model, GPU, API key or Docker installation.

From a directory where you want to keep the repository, run these commands in a terminal.

```bash
git clone https://github.com/aaronwxng/itera.git
cd itera
uv python install
uv sync --locked
uv run --locked python -c "import itera; print(itera.__file__)"
```

The final command should print a path ending in `src/itera/__init__.py`. This is an editable installation, so the next Python process sees your source changes without a reinstall.

- [`.python-version`](.python-version) selects Python 3.14.2 for development.
- [`pyproject.toml`](pyproject.toml) declares Python compatibility, the build backend and the Pytest and Ruff development dependencies.
- [`uv.lock`](uv.lock) records resolved versions. `uv sync --locked` creates or updates the local `.venv` and fails if the lockfile needs to change. Commit the lockfile and keep `.venv` local.

### Run checks

From the repository root, run the same checks as GitHub Actions. The `uv run` commands use the project environment without manual activation.

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Pytest runs the [package smoke test](tests/test_package.py) and [inference tests](tests/test_inference.py). Ruff checks for common coding mistakes and reports formatting differences. To apply formatting locally, run `uv run --locked ruff format .` and review the diff.

GitHub Actions runs these checks on Ubuntu for pushes to `main` and pull requests.

### Local generation on Apple silicon

After setup, run the fixed-prompt benchmark from the repository root. The first run installs optional dependencies and downloads roughly 870 MB of model files from Hugging Face. Later runs can reuse the cache.

```bash
uv run --locked --extra mlx python benchmarks/inference.py
```

The script prints JSON, including generated text. Treat the text as untrusted. The script never executes it. For default tests, omit the extra. To keep MLX installed while running tests, use `uv run --locked --extra mlx pytest`.

## Build status

| Milestone | Status |
| --- | --- |
| 0 · Project setup and CI | Complete |
| 1 · Local inference and measurements | Complete |
| 2 · Benchmark selection, sandboxing and baseline evaluation | Next |
| 3 · Configurable coding agent | Planned |
| 4 · Automated harness search | Planned |
| 5 · Architecture search | Exploratory |
| 6 · Infrastructure and scaling | Exploratory |
| 7 · Held-out evaluation and report | Planned |

## Repository layout

```text
src/itera/    Python package and local inference adapter
benchmarks/   Inference benchmark and recorded M1 Pro results
tests/        Package and inference tests
docs/         Experiment plan, design decisions and measurements
```

## Tech stack

| Component | Tools |
| --- | --- |
| Runtime and dependency management | Python 3.14 and uv |
| Local inference | MLX and MLX-LM on Apple silicon |
| Testing and code quality | Pytest, Ruff and [GitHub Actions](.github/workflows/ci.yml) |

## Documentation

- [Roadmap](docs/ROADMAP.md) outlines the milestones and what counts as evidence of completion.
- [Architecture notes](docs/ARCHITECTURE.md) explain the design choices, trade-offs and open questions.
- [Inference walkthrough](docs/INFERENCE.md) covers model selection, measurement methods and reproduction steps.

## Acknowledgments

- Yoonho Lee and colleagues for [Meta-Harness](https://yoonholee.com/meta-harness/), research on automating the design of model harnesses.
- The Qwen team for [Qwen2.5-Coder](https://github.com/QwenLM/Qwen2.5-Coder) and the MLX community for the [4-bit model conversion](https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit).
- The teams behind [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm) for the local inference tools.

## License

[MIT](LICENSE)
