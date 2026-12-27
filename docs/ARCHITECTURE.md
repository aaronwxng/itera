# Itera architecture

**Status.** Local inference is implemented. The agent runtime, evaluator and optimizer remain proposals. See the [roadmap](ROADMAP.md) for sequencing and [AGENTS.md](../AGENTS.md) for collaboration rules.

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

Generated programs are untrusted. Docker is a candidate isolation mechanism. Before running generated code, review the threat model, explain remaining risks and verify controls with controlled fixtures.

- Restrict filesystem access, privileges, network access and inherited secrets. Exclude host control sockets and sensitive mounts.
- Bound CPU, memory, process count, output and elapsed time. Verify termination and cleanup on failure.
- Separate public checks from private grading. Keep trusted scoring logic and expected answers outside the candidate's control. Specify how test inputs cross the boundary and how results are validated.
- Record incorrect answers, timeouts and infrastructure failures separately. Decide retry rules before comparing candidates.

## Experimental integrity

Separate optimization, validation and held-out tasks. Search uses optimization scores. Use validation to choose among promising designs, then freeze the procedure before final evaluation. Public benchmark exposure during model training remains a possible limitation.

Record the code revision, model and tokenizer revisions, quantization, dependencies, hardware, dataset version and split, prompt templates, configuration, decoding settings, seeds and budgets. Retain per-task traces, outcomes, input and output tokens, model and tool calls, timings and failure categories. Repeated runs may vary even with fixed seeds.

Compare correctness at comparable inference budgets. For example, compare revision against independent attempts with a predefined selection rule that cannot inspect private grades. Report total search cost separately from the cost of running the selected harness.

## Development environment — accepted 2026-12-26

Use Python 3.14 and uv. Both installed Python versions (3.13 and 3.14) resolved MLX-LM wheels in pip dry runs, so we kept the machine's default minor version. Model execution remains unverified. Compared with venv and pip, uv adds a developer tool but integrates environment creation and dependency locking.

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
