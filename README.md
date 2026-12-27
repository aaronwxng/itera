# Itera

**Better agents. Same model. Fixed budget.**

Itera investigates **automated search for AI agent harnesses**. Can a search algorithm discover a better way to run an agent than a developer designs by hand, given the same model and inference budget?

An **agent harness** is the software that decides when to call a model, which tools to use, what feedback to retain and when to stop. Itera treats those decisions as variables in an experiment. The model weights stay fixed.

## The problem

A retry can rescue a failed attempt. It can also consume the tokens an agent needs to verify its answer. A longer tool response might expose the exact cause of a failure, but leave less room for a revision. The best choice for one setting depends on the others.

This is a problem of **test-time compute**. Given a limited budget for solving a task, where should an agent spend it?

## The idea

Search over entire strategies. The planned optimizer will change one harness decision at a time, run the resulting agent across development tasks and use measured outcomes to decide which changes to keep. The final comparison will test whether those decisions transfer to unseen tasks and how much computation it took to discover them.

## First experiment · Python code generation

Suppose a coding agent has enough tokens left for one more attempt. Should it generate a fresh solution or inspect example test failures and revise its first answer?

Coding gives us a way to grade that decision with executable tests. Itera runs a fixed 1.5B model locally on Apple silicon. The [HumanEval+ split](benchmarks/humaneval-v1.json) reserves 100 problems for development, 32 for validation and 32 for the final comparison. Private grading results stay out of the agent’s context.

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

Equal token budgets can still lead to different runtimes, especially when a strategy runs tests. We’ll report the fraction of problems solved, input and output tokens, and latency. We’ll account for the cost of searching for a strategy separately from the cost of running it.

## Development results

**The first experiment exposed a formatting failure.** All 100 model responses began with a Markdown code fence despite instructions to return plain Python. The frozen baseline submitted each answer unchanged.

| Treatment of the same 100 responses | Tasks passing all tests |
| --- | ---: |
| [Raw source, as specified](benchmarks/development.jsonl) | 0/100 |
| [Post-hoc diagnostic removing one complete outer fence](benchmarks/fence-diagnostic.jsonl) | 65/100 |

An [independent repeat](benchmarks/development-repeat.jsonl) reproduced every answer and grade. The diagnostic used no additional model calls. It shows why future comparisons need the same extraction rule across strategies. Automated search and held-out evaluation are still ahead.

[Reproduce the experiment and inspect failures](docs/BASELINE.md)

### Local inference

On an M1 Pro, the 4-bit Qwen2.5-Coder 1.5B Instruct model took a median of **257 ms to generate 24 output tokens** across five requests after warm-up. All five used the same prompt.

[Reproduce the benchmark](docs/INFERENCE.md) · [Inspect the raw measurements](benchmarks/m1-pro.json)

## Quickstart

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). CI uses uv 0.14.0. The default checks require no model, GPU, API key or Docker installation.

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
| 2 · Benchmark selection, sandboxing and baseline evaluation | Complete |
| 3 · Configurable coding agent | Planned |
| 4 · Automated harness search | Planned |
| 5 · Architecture search | Exploratory |
| 6 · Infrastructure and scaling | Exploratory |
| 7 · Held-out evaluation and report | Planned |

## Repository layout

```text
src/itera/    Inference, dataset loading, sandbox and grading
benchmarks/   Experiment runners and per-task measurements
tests/        Unit tests and opt-in Docker fixtures
docs/         Experiment plan, design decisions and measurements
```

## Tech stack

| Component | Tools |
| --- | --- |
| Runtime and dependency management | Python 3.14 and uv |
| Local inference | MLX and MLX-LM on Apple silicon |
| Isolated evaluation | Docker and Python 3.14 |
| Testing and code quality | Pytest, Ruff and [GitHub Actions](.github/workflows/ci.yml) |

## Documentation

- [Roadmap](docs/ROADMAP.md) outlines the milestones and what counts as evidence of completion.
- [Architecture notes](docs/ARCHITECTURE.md) explain the design choices, trade-offs and open questions.
- [Inference walkthrough](docs/INFERENCE.md) covers model selection, measurement methods and reproduction steps.

## Related research

- Snell et al. (2024), [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314), study how to allocate computation at inference time. Itera asks how to make that choice for a small coding model under a fixed token budget.
- Chen et al. (2023), [Teaching Large Language Models to Self-Debug](https://arxiv.org/abs/2304.05128), explore how models can debug their own code. For Itera, that raises a question. When is debugging worth more than a fresh attempt?

## Acknowledgments

- The [EvalPlus team](https://github.com/evalplus/evalplus) for HumanEval+ and its extended test cases.
- The Qwen team for [Qwen2.5-Coder](https://github.com/QwenLM/Qwen2.5-Coder) and the MLX community for the [4-bit model conversion](https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit).
- The teams behind [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm) for the local inference tools.

## License

[MIT](LICENSE)
