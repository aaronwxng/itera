# Itera

**Can automated search design a better AI agent harness under a fixed compute budget?**

An agent’s *harness* decides when to call the model, what feedback to keep and when to retry. Itera investigates whether a search algorithm can make those decisions more effectively than a hand-written strategy while keeping model weights and token budgets fixed.

**Working today** · A Python evaluation pipeline runs local inference on Apple silicon, executes untrusted submissions in disposable Docker containers and records a reproducible result for each task. The first experiment uses Python programming problems because executable tests give each strategy the same scoring rule.

[Results](#first-experiment) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Roadmap](docs/ROADMAP.md)

## First experiment

**How much can output formatting change a benchmark score?** On 100 HumanEval+ development problems, Qwen2.5-Coder 1.5B Instruct wrapped every response in Markdown despite instructions to return plain Python. The baseline sent the raw text to Python, which rejected all 100 submissions.

| Evaluation | Tasks passing all base and additional tests |
| --- | ---: |
| [Raw output, as specified before the run](benchmarks/development.jsonl) | 0/100 |
| [Independent repeat with fresh generation](benchmarks/development-repeat.jsonl) | 0/100 |
| [Post-hoc diagnostic on the original responses](benchmarks/fence-diagnostic.jsonl) | 65/100 |

The diagnostic removed one complete outer code fence from 99 responses. One truncated response stayed unchanged. **The same model answers passed 65 tasks without another inference call.** This finding makes output extraction a control for future experiments. Every strategy needs the same extraction rule before we can attribute a difference in scores to search.

On an M1 Pro, the first run generated 16,513 tokens with a median request latency of 1.27 seconds. A second run on the same machine reproduced all 100 answers byte for byte. The [report tests](tests/test_reports.py) compare response hashes, token counts and grades.

[Reproduce the baseline and inspect failures](docs/BASELINE.md) · [Local inference measurements](docs/INFERENCE.md)

## Architecture

```mermaid
flowchart TD
    T[Development tasks] --> M[Local model via MLX]
    M --> S[Saved responses]
    S --> C[Candidate container]
    I[Private test inputs] --> C
    I --> R[Reference container]
    C --> G[Host grader]
    R --> G
    G --> E[Per-task reports]
```

Saving responses before grading lets us replay a run under a different evaluation rule without changing the model output. The host compares results from separate containers. A submission can see its test arguments, while reference code and expected answers stay outside its container. For polynomial root finding, the host checks the residual directly.

### Engineering highlights

- **[Inference](src/itera/inference.py)** · The adapter reuses a pinned 4-bit model, checks context limits and records prompt tokens, output tokens, latency and peak MLX memory. The [baseline](src/itera/baseline.py) allows one greedy request and up to 512 generated tokens per task.
- **[Execution isolation](src/itera/sandbox.py)** · Each container runs as a non-root user with a read-only root filesystem, no external network, no host mounts and all Linux capabilities dropped. Limits include one CPU, 256 MiB of memory, 16 processes, 12 seconds of wall time and 4 MiB of combined output. [Docker fixtures](tests/test_sandbox.py) exercise these controls and cleanup. See [residual risks](docs/BASELINE.md#execution-boundary).
- **[Evaluation](src/itera/grading.py)** · The [loader](src/itera/humaneval.py) verifies the archive checksum and exposes only task IDs and prompts. The [grader](benchmarks/grade.py) records candidate failures separately from infrastructure errors. The [frozen split](benchmarks/humaneval-v1.json) reserves 100 tasks for development, 32 for validation and 32 for final evaluation.

## What comes next

The configurable agent runtime and automated search are planned. The first design question is whether to spend remaining tokens on a fresh solution or revise an earlier one using feedback from public examples.

The planned optimizer will change one harness setting at a time and evaluate it on development tasks. After validation, the final experiment will compare direct generation, a hand-written harness and the selected strategy on held-out tasks. Search costs will be reported separately from the cost of running each strategy.

## Quickstart

Run the default tests with Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). They include checks against the published results and require no model download, GPU, Docker or API key.

```bash
git clone https://github.com/aaronwxng/itera.git
cd itera
uv python install
uv sync --locked
uv run --locked pytest
```

On Apple silicon, try one local inference benchmark. The first run downloads roughly 870 MB of model files. The script prints the generated text without executing it.

```bash
uv run --locked --extra mlx python benchmarks/inference.py
```

For full evaluation, follow the [Docker verification and reproduction steps](docs/BASELINE.md#reproduction) before running generated programs.

## Documentation

[Development setup](docs/DEVELOPMENT.md) · [CI workflow](.github/workflows/ci.yml) · [Architecture decisions](docs/ARCHITECTURE.md) · [Roadmap](docs/ROADMAP.md)

## Related research

- Snell et al. (2024), [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314), study how to allocate computation at inference time. Itera asks how to make that choice for a small coding model under a fixed token budget.
- Chen et al. (2023), [Teaching Large Language Models to Self-Debug](https://arxiv.org/abs/2304.05128), explore how models can debug their own code. For Itera, that raises a question. When is debugging worth more than a fresh attempt?

## Acknowledgments

- The [EvalPlus team](https://github.com/evalplus/evalplus) for HumanEval+ and its extended test cases.
- The Qwen team for [Qwen2.5-Coder](https://github.com/QwenLM/Qwen2.5-Coder) and the MLX community for the [4-bit model conversion](https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit).
- The teams behind [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm) for the local inference tools.

## License

[MIT](LICENSE)
