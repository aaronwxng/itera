# Itera roadmap

Can automated search improve an agent's ability to solve unseen coding problems and use computation efficiently while its model weights stay fixed?

**Milestones 0–6 are complete.** The [manual agent](AGENT.md) and direct generation with identical extraction solved the same 65/100 development tasks. Fifteen revisions added cost without increasing correctness. [Hillclimbing and exhaustive search](SEARCH.md#exhaustive-comparison) both selected direct generation on the development split. Milestone 5 includes a reusable Python interface and bounded execution graphs. The [concurrency benchmark and native-code assessment](SCALING.md) are complete. The original held-out evaluation remains pending.

The planning horizon is three to four months alongside a full-time internship. Aim for an end-to-end experiment by roughly week 10. Protect time for final evaluation by deferring advanced work if needed.

See the [collaboration guidelines](../AGENTS.md) and [architecture proposal](ARCHITECTURE.md).

## 0 — Project initialization

- [x] **0.1** Document collaboration rules, milestones and proposed architecture.
- [x] **0.2** Check Python compatibility with the intended inference stack. Compare standard venv and pip with uv, agree on a version and locking workflow, then verify a reproducible install.
- [x] **0.3** Compare flat and src package layouts. Add the smallest installable Python package and verify an import outside the repository.
- [x] **0.4** Agree on testing and style conventions. Add a package smoke test and configure Pytest and Ruff. Run tests, lint and formatting checks.
- [x] **0.5** Configure and verify GitHub Actions for checks that require neither a model download nor Apple hardware. [First successful run](https://github.com/aaronwxng/itera/actions/runs/52045076383).
- [x] **0.6** Document prerequisites, setup, checks and current status in the README. Repeat the instructions in a clean environment.

**Verification.** The [README](../README.md) commands passed on a fresh macOS checkout with a new Python 3.14.2 installation and an empty uv cache. The import, smoke test, lint and formatting checks left the checkout clean. The same test and Ruff commands passed on Ubuntu in CI.

**Learning checkpoint.** Explain how the version pin, project metadata, lockfile and local environment work together, why the package lives under `src/`, and what each CI check catches.

## Core experiment

| Milestone | Work | Evidence of completion |
| --- | --- | --- |
| 1 — Local inference | Compare small quantized coding models, select one and wrap local generation. Learn tokenization, context limits and quantization. | Repeat a fixed prompt and record model revision, settings, token counts, latency, throughput and memory where measurable. |
| 2 — Baseline evaluation | Investigate HumanEval+ and MBPP+, define splits and scoring, and verify sandbox controls before running generated code. Learn when pass@k is meaningful. | Reproduce a direct-generation baseline on development tasks from saved settings and inspect task outcomes, including failures. |
| 3 — Agent runtime | Implement configurable prompts, tools, context handling, bounded retries and verification. | Trace a manual harness on the same development tasks and test termination on success, failure and budget exhaustion. |
| 4 — Automated optimization | Define valid mutations and an acceptance rule. Implement hillclimbing and compare it with exhaustive search on a tiny space. | Replay a search from recorded inputs and explain each acceptance or rejection without consulting held-out tasks. |

## 2 — Baseline evaluation

- [x] **2.1** Select a benchmark and pin the dataset release. [HumanEval+](https://github.com/evalplus/evalplus/blob/master/evalplus/data/humaneval.py) v0.1.10 was selected for its function signatures and docstrings. [MBPP+](https://github.com/evalplus/evalplus/blob/master/evalplus/data/mbpp.py) v0.2.0 offers more tasks but needs task-specific input conversions.
- [x] **2.2** Freeze task splits, generation settings, scoring and failure handling before collecting results.
- [x] **2.3** [Load](../src/itera/humaneval.py) the pinned dataset and test that model prompts exclude private grading fields.
- [x] **2.4** Verify isolation, resource limits and cleanup with controlled fixtures.
- [x] **2.5** Test the evaluator against known correct, incorrect and failing submissions.
- [x] **2.6** Run and reproduce a direct-generation baseline on development tasks. Report outcomes, token counts and timings.

## 3 — Agent runtime

- [x] Use the same complete single-fence extraction rule for direct and manual submissions.
- [x] Implement configurable instructions, bounded revision context, public verification and shared output limits.
- [x] Test early success, unsupported examples, tool failures, exhausted attempts and token exhaustion.
- [x] Trace the full development split and separate model and tool costs from final grading.

## 4 — Automated optimization

- [x] **4.1** Define a [finite search space](../src/itera/search.py) and test all valid one-setting changes from the manual agent and its alternatives.
- [x] **4.2** Freeze the development objective, tie handling, acceptance rule and search budget.
- [x] **4.3** Implement hillclimbing and replay decisions from recorded scores.
- [x] **4.4** Compare the search trajectory and cost with exhaustive evaluation of the same candidates.

## Advanced work, subject to evidence and time

- [x] **5.1 — Custom agent integration.** Share search mechanics with the coding experiment and verify a [second domain](INTEGRATION.md) using a custom benchmark and evaluator.
- [x] **5.2.1 — Bounded execution graphs.** Validate workflow transitions, trace a planning call and replay the manual retry policy. See the [graph guide](GRAPHS.md).
- [x] **5.2.2 — Graph mutations.** Verify two reversible edits and [compare two policies per family](GRAPHS.md#paired-development-pilot) on ten development tasks. Retain the original search space.

## 6 — Infrastructure and scaling

- [x] **6.1** Measure sequential container startup, execution, removal, CPU, memory, throughput and latency percentiles on saved development submissions.
- [x] **6.2** Compare bounded concurrency against the same sequential workload. Verify outcomes, cleanup and resource use.
- [x] **6.3** Profile host CPU demand and decide whether to introduce C++. Deferred after measuring low parent CPU use.
- [x] **6.4** Persist per-example rewards in SQLite and verify interrupted search recovery.
- [x] **6.5** Generalize search spaces to named parameter grids.
- [x] **6.6** Add a trusted Python agent adapter and optimization CLI.
- [x] **6.7** [Evaluate two synthetic integrations](INTEGRATION.md#synthetic-experiments) outside the coding runtime and report gains and failures.

Distributed execution, fine-tuning and advanced inference optimization are stretch goals. Fine-tuning would require a separate experiment from the fixed-weight comparison.

## 7 — Final experiments and report

- [x] [Freeze candidate selection](PROTOCOL.md), comparison budgets, metrics and evaluation procedure before using held-out tasks.
- [ ] Validate and lock the winner.
<!-- Freeze candidate selection, comparison budgets, metrics and evaluation procedure before using held-out tasks.
- [ ] Compare direct generation, a manual harness and the selected optimized harness. Include a compute-matched baseline and report search cost separately.
- [ ] Remove individual components to measure their contributions. Compare search algorithms if implemented.
- [ ] Publish reproducible instructions, results, variability, limitations and unsuccessful experiments in a technical report.

**Minimum success** requires milestones 0–4 and a reproducible final comparison in milestone 7. A measured result showing no improvement is valid.
