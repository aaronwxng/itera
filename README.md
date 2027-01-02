# Itera

**Can automated search design a better AI agent harness under a fixed compute budget?**

An agent’s *harness* decides when to call the model, what feedback to keep and when to retry. Itera investigates whether a search algorithm can make those decisions more effectively than a hand-written strategy while keeping model weights and token budgets fixed.

**Bring your own agent** · Give Itera a trusted Python callable, labeled examples, a scoring function and settings to explore. The [Python API and CLI](docs/INTEGRATION.md) support finite grids, hillclimbing and SQLite resume. Two [small synthetic experiments](docs/INTEGRATION.md#synthetic-experiments) demonstrate ticket routing and retrieval with a local language model.

**Coding benchmark** · A configurable Python agent runs locally on Apple silicon, checks generated code in disposable Docker containers and revises failed submissions within a token budget. A separate grader scores the final answer. The first experiment uses Python programming problems because executable tests give each strategy the same scoring rule.

[Results](#held-out-results) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Roadmap](docs/ROADMAP.md)

## Try your own agent

Wrap a trusted Python agent as a function of an input and a configuration. Supply labeled development examples, a scoring function and an ordered set of configurations. Itera evaluates each configuration on the same inputs and keeps the highest mean score.

```bash
uv run --locked python examples/routing.py
```

The [ticket routing example](examples/routing.py) tunes an escalation threshold on four synthetic cases without a model or Docker. See [the integration guide](docs/INTEGRATION.md) for the API, budgets and limitations.

## Manual agent

**Did revising failed answers help?** On 100 HumanEval+ development tasks, the [manual agent](src/itera/agent.py) solved the same 65 problems as direct generation. Both strategies used the same output extraction rule and a 512-token output cap per task.

| Strategy | Solved | Model calls | Input tokens | Output tokens |
| --- | ---: | ---: | ---: | ---: |
| [Direct generation](benchmarks/fence-diagnostic.jsonl) | 65/100 | 100 | 17,896 | 16,513 |
| [Public checks and one optional retry](benchmarks/manual.jsonl) | 65/100 | 115 | 23,583 | 19,504 |

The agent checked examples from the public prompt in Docker. Six of 15 retries repeated the original answer exactly. Five ran out of tokens. This strategy spent more computation without improving correctness on the development set.

[Inspect the traces and reproduce the experiment](docs/AGENT.md)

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
    M --> V[Public verification in Docker]
    V -->|Failure with budget remaining| M
    V -->|Stop| S[Saved final responses]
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

## Automated search

The [hillclimber](src/itera/search.py) explored four of 12 configurations using recorded development scores. It selected one 512-token attempt without public checks. That strategy matched the manual agent’s 65 solves while using 8,678 fewer tokens. A 256-token cap reduced the score to 55. [Replay the search](docs/SEARCH.md) to inspect the cost accounting and each accepted or rejected change.

[Exhaustive search](docs/SEARCH.md#exhaustive-comparison) checked all 12 configurations and selected the same strategy. Hillclimbing evaluated four configurations. The first four in enumeration order also included the winner. These results apply to the development split only.

## Configurable workflows

The [graph runner](docs/GRAPHS.md) supports planning, generation, public checks and revision under shared token and transition limits. Its retry workflow matched all 100 saved manual traces in offline replay. Two reversible edits toggle planning and revision. In a [ten-task pilot](docs/GRAPHS.md#results), the best plan-first policy solved four problems and the best linear policy solved seven.

## Sandbox performance

A [sequential profile](docs/PROFILING.md) of 100 saved submissions on an M1 Pro measured 2.48 attempts per second. Launch through worker readiness and container removal accounted for 61.2% of container wall time. This benchmark isolates submission execution from inference and reference grading.

With [four bounded workers](docs/SCALING.md), submission throughput rose from 2.47 to 6.52 attempts/s across two passes per setting on the same laptop. Mean per-run p95 latency increased from 0.75 to 1.14 seconds. The direct grader accepts `--workers 4` and defaults to sequential execution.

## Held-out results

The selected policy was direct generation. It used **31.7% fewer tokens** than the manual agent across 32 held-out tasks (11,450 vs. 16,773). Direct, manual and fresh retry solved the same 19 of 31 gradable tasks. One official reference exceeded the sandbox output limit. The [final report](docs/FINAL.md) covers the missing grade, search costs, component tests and reproduction.

## Quickstart

Run the default tests with Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). They include checks against the published results and require no model download, GPU, Docker or API key.

```bash
git clone https://github.com/aaronwxng/itera.git
cd itera
uv python install
uv sync --locked
uv run --locked pytest
```

Try a four-configuration search without a model. Agent files run with your local permissions.

```bash
uv run --locked itera optimize --agent examples/agents/support.py \
  --benchmark examples/agents/support-dev.json --space examples/agents/support-grid.json --budget 4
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
