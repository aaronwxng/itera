# Itera

Can automated search improve a coding agent’s accuracy on unseen problems while keeping model weights and computational budgets fixed?

Itera will explore this question by changing the **agent harness**, the software that decides when to call the model, use tools and revise an answer. For example, under the same token budget, is it better to generate two independent solutions or use feedback from example tests to revise the first one?

The planned experiment compares direct generation, a manually designed harness and an automatically optimized harness. It will track correctness, token use and latency on held-out tasks, with search costs reported separately.

## Current status

Itera runs a pinned, 4-bit Qwen2.5-Coder 1.5B model locally on Apple silicon. On one M1 Pro, the median of five warm requests was **257 ms for 24 output tokens**. This measures inference speed on a single prompt. Correctness evaluation, agent execution and automated search are future milestones.

[Inference walkthrough](docs/INFERENCE.md) · [Raw measurements](benchmarks/m1-pro.json) · [CI workflow](.github/workflows/ci.yml)

See the [roadmap](docs/ROADMAP.md) for milestones and the [architecture notes](docs/ARCHITECTURE.md) for design decisions and open questions.

## Development setup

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

## Run checks

From the repository root, run the same checks as GitHub Actions. The `uv run` commands use the project environment without manual activation.

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Pytest runs the [package smoke test](tests/test_package.py). Ruff checks for common coding mistakes and reports formatting differences. To apply formatting locally, run `uv run --locked ruff format .` and review the diff.

GitHub Actions runs these checks on Ubuntu for pushes to `main` and pull requests.

## Local generation on Apple silicon

After setup, run the fixed-prompt benchmark from the repository root. The first run installs optional dependencies and downloads roughly 870 MB of model files from Hugging Face. Later runs can reuse the cache.

```bash
uv run --locked --extra mlx python benchmarks/inference.py
```

The script prints JSON, including generated text. Treat the text as untrusted. The script never executes it. For default tests, omit the extra. To keep MLX installed while running tests, use `uv run --locked --extra mlx pytest`.

## License

[MIT](LICENSE)
