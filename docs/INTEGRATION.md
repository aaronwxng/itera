# Optimize a Python agent

An adapter tells Itera how to call your agent and what counts as success. For example, a support workflow can route low-confidence predictions to a human. The [runnable example](../examples/routing.py) uses four synthetic classifier outputs to test three thresholds.

```python
from operator import eq
import itera


def route(prediction, threshold):
    queue, confidence = prediction
    return queue if confidence >= threshold else "human"


result = itera.optimize(
    agent=route,
    benchmark=[
        itera.Example(("billing", 0.95), "billing"),
        itera.Example(("account", 0.75), "account"),
        itera.Example(("billing", 0.55), "human"),
        itera.Example(("account", 0.35), "human"),
    ],
    evaluator=eq,
    search_space=[0.4, 0.6, 0.8],
    budget=3,
)
print(result.best_config, result.best_score)  # 0.6 1.0
```

The first threshold gets three cases right. The middle one gets all four right. The last one escalates a case that should have gone to the account queue. These are development scores on a toy fixture. Set aside independent examples before selecting a policy for deployment.

## Integration contract

- **Agent** — `agent(input, config)` returns a prediction. Wrap an existing class or API client in this function. Reset state between cases and treat inputs as read-only.
- **Benchmark** — a finite nonempty iterable of `itera.Example(input, expected)`. Only the input is passed to the agent. The iterable is materialized once and reused.
- **Evaluator** — `evaluator(prediction, expected)` returns a finite number or Boolean. Higher mean reward wins. Exact ties keep the current configuration. For cost-sensitive tasks, return usage alongside predictions and define how the evaluator accounts for it.
- **Search space** — a finite ordered iterable of distinct hashable settings. Use tuples or frozen dataclasses for multiple knobs. The first setting is the baseline. To evaluate only that setting, set `budget=1`.
- **Budget** — maximum number of distinct configurations, including the baseline. Three settings and four examples allow 12 agent calls. Enforce token limits, timeouts and spend limits in your adapter.
- **Results** — inspect `best_config`, `best_score`, `scores`, `decisions` and `stop`. Exceptions propagate so a failed evaluation cannot silently become a score.

The default scan follows the supplied order. For hillclimbing, supply a function returning a finite ordered list of neighbors for each setting. For the example above, define this function first and add `neighbors=nearby` to the call.

```python
def nearby(c):
    return {0.4: [0.6], 0.6: [0.4, 0.8], 0.8: [0.6]}[c]
```

Search restarts on the first strict improvement and reuses scores within the run. A local optimum may miss better configurations elsewhere. Use a stable evaluation protocol for noisy agents.

**Trust boundary.** Callbacks run locally with your own permissions. Use trusted code and mock external side effects. The HumanEval+ sandbox applies only to the dedicated coding runner. Never execute generated programs directly in a callback. Itera cannot automatically discover an external agent's settings, supply a grading rule or guarantee improvement.

## Resume an interrupted experiment

Pass `checkpoint=itera.Checkpoint(Path("runs.sqlite3"), "routing", "v1")` to `optimize` after importing `Path` from `pathlib`. Repeat the same call to resume. Use one writer and stable, read-only JSON values or tuples. Change the revision and use a new run ID whenever model, agent, evaluator or neighborhood behavior changes. Completed examples reuse their scores. In-flight calls may run again, so mock irreversible effects. Inspect `runs` for the winner index and stop reason and `rewards` for per-candidate example scores. The coding benchmark scripts keep their original trace format.

## Named parameters

Supply a mapping such as `search_space={"threshold": [0.4, 0.6], "retry": [False, True]}`. The agent receives an immutable mapping and can use `config["threshold"]`. Convert a winner to a plain dictionary with `dict(result.best_config)`. Each axis takes a nonempty list or tuple of distinct finite JSON scalars. Use labels for tools and resolve them inside your trusted adapter.

For hillclimbing, construct `grid = itera.Grid(choices)`, then pass `search_space=grid, neighbors=grid.neighbors`. Each move changes one parameter. The last axis varies fastest in ordered scans. Candidate count multiplies across axes. The optimizer materializes the whole grid even with a smaller evaluation budget, so keep grids small. Existing lists of hashable configurations still work.

## Command line

After `uv sync --locked`, run a trusted local Python file with the installed command.

```bash
uv run --locked itera optimize --agent agent.py --benchmark cases.json --space grid.json --budget 4
```

The file defines `agent(value, settings)` and optionally `evaluator(prediction, expected)`. Exact equality is the default. For a client class, use `agent = itera.adapt(Client, method="invoke")`. This constructs a fresh client with the configuration as keyword arguments for each case. For expensive models, load the shared model once and wrap it in a function. Install imported packages in the active environment. The CLI reserves stdout for the JSON report and redirects Python prints from adapter loading, agent calls and evaluation to stderr. Route subprocess output and native writes to stderr yourself.

- `cases.json` contains an array such as `[{"input": 2, "expected": 4}]`.
- `grid.json` contains an object such as `{"factor": [1, 2]}`. A matching adapter could define `def agent(value, settings): return value * settings["factor"]`.
- Use `--strategy hillclimb` to explore neighbors or the default `scan` for declaration order.
- Add `--db runs.sqlite3 --run-id demo --revision v1` for recovery. The CLI adds a digest of the adapter file to the revision. Version other dependencies yourself.

The CLI executes the file with your privileges, including its top-level code. Only use adapters you trust. Keep credentials out of configurations and logs. The output includes configuration values and scores.

## Synthetic experiments

The [runner](../benchmarks/integrations.py) scans four configurations on six development cases per task. It then scores the first configuration and development winner separately on six different inputs each, using singleton grids. Each task costs 24 search calls and 12 evaluation calls. The [report](../benchmarks/integrations.json) records every development score, settings, fixture hashes and model revision.

| Task | Starting settings | Selected settings | Development | Separate evaluation |
| --- | --- | --- | --- | --- |
| Ticket routing | Threshold 0.5, ignore flags | Threshold 0.7, review flagged tickets | 3/6 → 6/6 | 4/6 → 5/6 |
| Directory questions | One document, literal query | Two documents, expand synonyms | 3/6 → 5/6 | 2/6 → 6/6 |

The router consumes simulated classifier outputs. At 0.7 it escalates a valid account ticket with confidence 0.69. The directory uses word overlap and pinned Qwen generation capped at 12 tokens. Two documents without expansion reduced development accuracy to 2/6. We score the building name ignoring case, surrounding whitespace and trailing periods.

These are small, hand-authored integration checks. The questions reuse the same six facts and the alias table encodes domain knowledge. A single answer changes accuracy by nearly 17 percentage points. Neither experiment establishes production gains or uses the coding holdout.

Reproduce both on Apple silicon with the model cached after the README inference quickstart.

```bash
HF_HUB_OFFLINE=1 uv run --locked --extra mlx python benchmarks/integrations.py
```
