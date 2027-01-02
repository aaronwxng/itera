# Itera architecture

**Status.** Local inference, the evaluator and the manual agent runtime are implemented. The candidate space is implemented. The development scorer and replayable first-improvement search are implemented. See the [roadmap](ROADMAP.md) for sequencing and [AGENTS.md](../AGENTS.md) for collaboration rules.

## Experimental boundary

Keep model weights, model revision and quantization fixed within a comparison. Change the harness, meaning the software that decides when to call the model, what context to supply, which tools to use and when to stop. An agent is the running combination of that harness, a model, tools and task state.

The evaluation harness grades the resulting answer independently. Itera acts as a meta-harness by searching over harness designs using those grades.

## Proposed flow

Start with one Python application with separate modules. Ordinary function calls make it easy to trace a single task and test each component. A single process limits independent scaling, but separate services would add network failures and deployment work before we know the bottleneck. Untrusted execution needs a separate isolation boundary from the outset.

```text
Experiment controller
  ├── Optimizer proposes a configuration and receives search scores
  ├── Evaluator selects tasks and enforces the comparison protocol
  │     ├── Agent runtime receives only the public task and budget
  │     │     ├── Inference adapter calls the fixed model
  │     │     └── Tool runner requests isolated public checks
  │     └── Grader requests separate isolated evaluation of final answers
  └── Experiment store records inputs, traces, outcomes and costs
```

For a palindrome task, direct generation returns the first solution. A verification harness might run a public example, feed back an error and allow one revision. Both submit a final answer to the same grader. Private test details stay out of the agent's context.

## Component choices to evaluate

| Component | Starting proposal | Trade-off or reason to revisit |
| --- | --- | --- |
| Inference | Wrap MLX-LM behind a small generation interface returning text and usage measurements. | Local execution suits Apple silicon. Measure memory and throughput before selecting model size or parallelism. A remote provider would change cost and latency. |
| Runtime | Begin with a bounded loop and typed configuration. Consider Pydantic if validation becomes complex. | Explicit control flow is easy to debug. Introduce graphs only when branching strategies become difficult to express. |
| Evaluation | Start with a small development subset and one scoring protocol. | Small samples speed iteration but make rankings noisy. Check difficulty and variability before scaling search. |
| Storage | Consider SQLite for task results and experiment metadata. | Local queries simplify comparisons. Revisit storage if concurrent writes become a measured constraint. |
| Search | Mutate one valid setting at a time and keep improvements under a fixed budget. | Hillclimbing is easy to trace but can stall at a local optimum. Compare with exhaustive search when the space is small. |
| Execution | Measure sequential runs before introducing workers. | Multiple model calls compete for shared memory. Profile inference and grading separately. |

## Execution and grading boundary

Generated programs are untrusted. The approved Docker boundary uses one disposable container per submission and a separate reference container. Host comparison keeps expected answers private at the cost of container startup and serialization. Running both programs in a single interpreter would expose the reference to the submission. See the [verified controls, residual risks and results](BASELINE.md). Repeat the fixture checks before running generated code.

- Restrict filesystem access, privileges, network access and inherited secrets. Exclude host control sockets and sensitive mounts.
- Bound CPU, memory, process count, output and elapsed time. Verify termination and cleanup on failure.
- Separate public checks from private grading. Keep trusted scoring logic and expected answers outside the candidate's control. Specify how test inputs cross the boundary and how results are validated.
- Record incorrect answers, timeouts and infrastructure failures separately. Decide retry rules before comparing candidates.

## Experimental integrity

Separate optimization, validation and held-out tasks. Search uses optimization scores. Use validation to choose among promising designs, then freeze the procedure before final evaluation. Public benchmark exposure during model training remains a possible limitation.

Record the code revision, model and tokenizer revisions, quantization, dependencies, hardware, dataset version and split, prompt templates, configuration, decoding settings, seeds and budgets. Retain per-task traces, outcomes, input and output tokens, model and tool calls, timings and failure categories. Repeated runs may vary even with fixed seeds.

Compare correctness at comparable inference budgets. For example, compare revision against independent attempts with a predefined selection rule that cannot inspect private grades. Report total search cost separately from the cost of running the selected harness.

## Development environment — accepted 2026-12-26

Use Python 3.14 and uv. Both installed Python versions (3.13 and 3.14) resolved MLX-LM wheels in pip dry runs, so we kept the machine's default minor version. This check preceded model execution. Compared with venv and pip, uv adds a developer tool but integrates environment creation and dependency locking.

The local pin in `.python-version` selects 3.14.2. The project accepts 3.14 patch releases. Keep `pyproject.toml` and `uv.lock` under version control and recreate the ignored `.venv` with `uv sync --locked`. Use `uv run --locked python` to run the project interpreter.

Verified offline with uv 0.14.0 in the repository and a fresh temporary directory on the same Mac. The lockfile was unchanged. This initial check preceded packaging.

## Python packaging — accepted 2026-12-26

Use a regular package under `src/itera`. A flat layout can let imports succeed from the repository root even when installation is broken. The extra directory makes that mistake easier to catch. Keep `__init__.py` lightweight so importing Itera requires no model or hardware setup.

Use `uv_build` for its built-in support for this layout. The build requirement follows uv 0.14's template and adds no runtime dependencies. Revisit the backend if we need custom build steps.

Verified on Python 3.14.2 that the editable installation imports from `src/itera` inside and outside the repository. A wheel installed in a clean environment imported from its own `site-packages` directory.

## Development checks

Pytest discovers tests under `tests/`. Its importlib mode avoids adding test directories to the import path, so the smoke test relies on the installed package. Ruff uses `src/` as the source root and default lint and formatting rules.

Run `uv run --locked pytest`, `uv run --locked ruff check .` and `uv run --locked ruff format --check .` before committing. All three passed in a fresh environment on the development Mac. A separate runtime check confirmed that Itera imports after `uv sync --locked --no-dev` removes both tools.

## Local inference — implemented

The [inference module](../src/itera/inference.py) exposes a structural Python protocol. A caller needs only a compatible `generate` method. MLX imports and weight loading happen when constructing the adapter, so Linux tests can supply stand-ins. Reuse one instance sequentially because resetting MLX peak memory affects the entire process. See the [model choice, measurements and limitations](INFERENCE.md).

## Open decisions

1. Does the selected model provide useful variation on a candidate benchmark within the machine's memory and time limits?
2. Which sandbox controls and grading protocol can we verify locally?
3. Which metric, budget and acceptance rule will guide selection when scores are noisy?

As choices are approved, record the date, decision, rationale, alternatives, consequences and verification status here.

## Baseline benchmark — approved and loader verified

Use the full [HumanEval+ v0.1.10 archive](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10). Function signatures and docstrings simplify the first prompt format. MBPP+ provides more tasks but requires additional input conversions. With only 164 tasks, small score differences on any subset will be hard to interpret.

The trusted loader verifies the compressed bytes against the SHA-256 recorded from the release, then retains only task IDs and verbatim prompts. The archive contains private answers and inputs. Keep it outside candidate workspaces. Field selection alone provides no process isolation.

To repeat the loader check after project setup, run from the repository root. This reads data without executing benchmark code.

```bash
archive_dir=$(mktemp -d)
curl -fL https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz -o "$archive_dir/tasks.gz"
uv run --locked python -c 'from pathlib import Path; import sys; from itera.humaneval import load_tasks; tasks = load_tasks(Path(sys.argv[1])); assert len(tasks) == len({t.task_id for t in tasks}) == 164' "$archive_dir/tasks.gz"
```

## Baseline protocol — approved and implemented

- Sort IDs by the SHA-256 digest of the UTF-8 string `itera-v1/` followed by the task ID. Save the first 100 IDs for development, the next 32 for validation and the last 32 for the final comparison. The pipeline check uses only the first 10 development IDs. Keep check results separate from the full 100-task run. The [saved split](../benchmarks/humaneval-v1.json) contains IDs only. Hash ordering avoids dependence on archive order but does not balance difficulty.
- For direct generation, request one complete Python solution per task with a 512-output-token cap. The [baseline implementation](../src/itera/baseline.py) prepends a fixed instruction to the verbatim task prompt. Use the pinned MLX adapter with greedy decoding. Count all chat-template input tokens separately from generated tokens. Submit raw output unchanged, including on cutoff. This avoids heuristic repairs but Markdown wrappers can cause failures.
- Score one attempt per task. Require all base and additional tests to pass. Count invalid answers, exceptions and timeouts as failures. Record infrastructure failures separately and withhold aggregate results until they are resolved. Report counts, fraction solved, tokens and latency. No private feedback goes back to the model.

## Manual agent runtime — implemented 2026-12-27

The [agent](../src/itera/agent.py) runs a sequential loop with an injected inference backend and public verification function. A frozen configuration and ordinary Python calls make transitions inspectable without a workflow framework. This limits the initial strategy to linear retries. Branching strategies and automated decisions about tool use remain future options.

For the [manual experiment](AGENT.md), reapply the earlier single-fence diagnostic rule consistently to generation, public checking and grading. Keep the original raw baseline intact. Use the last response on every task. Selecting the best attempt using private tests would give the agent information it could never use in deployment.

The public tool can only use the task prompt and submission. It parses literal examples in the pinned dataset and sends their arguments to the existing Docker runner. Some prompts have no supported examples, so record callable-only checks separately. The agent can retry after a public failure. It never receives private tests or a final score. A separate process grades only completed development traces. This separation relies on trusted orchestration code and on the sandbox for untrusted submissions.

Bound generation by both total output tokens and maximum attempts. The revision prompt contains only the original task, the latest candidate and bounded feedback. This costs fewer input tokens than an accumulating transcript but may discard useful context. Input tokens, output tokens, verifier calls and timings are recorded separately. A shared output cap is insufficient for a compute-matched claim.

## First search space — implemented 2026-12-28

The [search module](../src/itera/search.py) enumerates 12 configurations in a fixed order. For each per-call cap (512 or 256 output tokens), it includes six policies.

- One attempt without public verification.
- One attempt with verification. This measures tool overhead and connects the unchecked policy to the retry policies through single-setting changes.
- Four policies permitting a second attempt after a failed check. Cross two revision instructions with two source history limits (3,000 or 512 characters).

The original manual configuration is the starting point. Every candidate keeps the initial instruction and 512-token total output ceiling. A 256-token call cap leaves room for a retry but can truncate an otherwise correct first answer. A one-shot policy can leave budget unused. Measure actual input, output and tool costs separately.

A mutation changes exactly one setting. Inactive revision settings retain their defaults, avoiding duplicate one-shot policies. The [tests](../tests/test_search.py) verify the entire graph is connected. A hillclimber that requires strict improvement may still stop at a tie or a local optimum. Enumerating all candidates makes that limitation testable on a small space. No candidate ranking or benchmark run is part of this step.

## Development objective and hillclimbing — 2026-12-28

[Search v1](SEARCH.md) orders candidates by solves, then total tokens, then public checks. A weighted sum would require choosing how many tokens a solve is worth. A strict priority order avoids that conversion but can favor a costly single-task gain. First improvement under four distinct evaluations avoids scoring every neighbor up front. A callback supplies scores, so the same loop can replay reports offline. The verified run used cached and newly measured development data. The [exhaustive comparison](SEARCH.md#exhaustive-comparison) confirmed the same winner across all 12 candidates. Enumeration costs more logical evaluations but gives a reference optimum for this finite space. To limit new work, the collector shares first responses, exact revision requests and public checks within tasks. The separate grader caches raw answer hashes by task. This assumes stable decoding and grading. We report logical strategy costs and incremental work separately.

## Custom agent integration — implemented 2026-12-28

The original experiment tests harness optimization on unseen coding tasks. The [Python interface](INTEGRATION.md) extends the project to other trusted agents. Both paths use the same ordered scan and first-improvement search. The coding experiment retains its original configuration order, budget and correctness-first scoring rule. The generic API maximizes mean reward. It does not infer a trade-off between cost and correctness.

Ordinary functions keep adapters independent of MLX and Docker. A service or plugin registry would add deployment and discovery work before there is evidence those are needed. The trade-off is that user callbacks share a process and require trust. The synthetic routing example verifies integration mechanics only. Both recorded coding searches replay unchanged.

## Bounded execution graphs — implemented 2026-12-29

The original loop could revise an answer after a failed check. It could not spend a separate model call on planning or route a failed check to fresh generation. The opt-in [graph runner](GRAPHS.md) represents those choices with immutable nodes and named edges. It shares prompts and extraction rules with the existing loop. The frozen 12-policy search continues to use the original runtime.

Validation follows reachable edges from the first node and checks action prerequisites in linear time. Verification can loop back to a code-producing action on failure. The transition bound prevents an infinite sequence of zero-token calls. The inference and tool backends remain responsible for individual call timeouts. Keeping both runners preserves experiment reproducibility but creates a risk of drift. Parity tests cover both success and failure paths.

Replaying the 100 saved manual development traces with their recorded generations and public checks matched the original runner's model requests, check inputs, output limits, submitted source and stopping reasons. This was an offline control-flow check. The subsequent pilot below tests planning on real tasks.

## Graph mutations — implemented 2026-12-29

Restrict mutations to four canonical workflows. Toggle the planning stage or the revision branch as a unit. Arbitrary edge rewrites risk invalid transitions or unreachable nodes and complicate interpretation. The trade-off is that custom graphs outside this family require their own mutation rules. The existing configuration search and its frozen scores are unchanged.

In the [ten-task pilot](GRAPHS.md#results), each family had two evaluations and the same per-task output cap. The best linear workflow solved seven tasks and the best planned workflow solved four. Planning spent additional input tokens and calls. There is no evidence here to justify expanding the main search space. The sample is small and was already used for development.

## Sequential profiling — 2026-12-30

The [benchmark](PROFILING.md) adds opt-in telemetry to the same sandbox command used by grading. Ordinary runs keep their original output protocol. Host wall clocks measure readiness, removal and lifecycle time. Worker process counters estimate CPU and peak resident memory without an external sampling dependency. These diagnostics are untrusted and never determine grades. The combined startup and removal share warrants a bounded concurrency experiment. Native code remains deferred because this measurement does not isolate Python overhead.

## Bounded concurrency and native-code assessment — 2026-12-30

The direct grader accepts one to four workers. Threads overlap independent Docker waits and preserve input order without separate Python processes. Sequential operation remains the default because parallel execution increased per-container tail latency. The bounded queue limits active containers but the ordered parallel result list still uses linear memory. Infrastructure failures invalidate the batch and running callbacks finish cleanup before control returns.

The [scaling study](SCALING.md) found matching outcomes and higher submission throughput. Parent CPU averaged 3.29% of one core at four workers. Defer a C++ port until host computation becomes a measured constraint. This decision concerns the scheduler, not inference, worker code or Docker internals.

## SQLite checkpoints — 2026-12-31

The custom optimizer accepts an optional single-writer checkpoint. Commit a finite reward after each example. On resume, deterministic search replays cached examples in order, so the same configurations count against the original budget. This trades a transaction per example for fine-grained recovery. A failed or interrupted call before commit can repeat. Callbacks must be deterministic and safe to retry. The run identity includes ordered cases, configurations, strategy type, budget and a caller-supplied revision for agent, model, evaluator and neighbor behavior. SQLite stores a fingerprint and rewards, plus run metadata and final winner index. It does not store raw examples or credentials. Keep the database private.

## Named grids — 2026-12-31

A named grid expands an ordered Cartesian product into immutable settings. This keeps deterministic replay and permits one-axis mutations without a third-party tuning library. The current search validates and materializes all configurations up front. For large or constrained spaces, supply an explicit shortlist. Parameter order and values are part of checkpoint identity.

## Adapter and command line — 2026-12-31

A trusted Python file supplies a plain agent function and optional evaluator. The CLI maps JSON input into the same optimizer used by the Python API. The factory adapter constructs an independent client per example to limit state leakage. Direct function adapters can share expensive resources. No framework SDK or network service is required.

### Non-coding integration checks (6.7)

The [integration runner](../benchmarks/integrations.py) uses the public CLI for a deterministic router and a retrieval agent sharing the local MLX backend. Separate processes reload the model but prevent search state from carrying into evaluation. Each evaluation receives one fixed configuration. Model answers are compared as text. The trusted Python adapters run on the host. See [results and limitations](INTEGRATION.md#synthetic-experiments).

## Final comparison

The [frozen protocol](PROTOCOL.md) uses shared greedy prefixes and scores identical submissions once per task. Report logical per-policy usage separately from physical search costs. Only the benchmark driver sees private grades after all answers for a split are fixed.

The [final report](FINAL.md) records two reference failures. Both runs stopped and retained all generations. The replays omit one named reference per split from correctness while charging all token costs. Validation pairs shared an answer there. Final pairs could differ, so the report includes bounds. Future work should preflight reference resource needs separately before freezing a new benchmark.
