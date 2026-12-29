# Bounded coding workflows

A graph describes which action runs next. A run follows one path through the graph and records every step. This makes it possible to change the order of model and tool calls while keeping the model fixed.

| Preset | Path | After a failed public check |
| --- | --- | --- |
| `RETRY` | Generate → verify | Revise and check again while budget remains |
| `PLAN_FIRST` | Plan → generate → verify | Submit the draft |

## Try a trace without a model or Docker

This example uses a scripted model and a simulated public check. No Python submission runs.

```python
from unittest.mock import Mock

from itera.agent import Check
from itera.graph import PLAN_FIRST, run_graph
from itera.humaneval import Task
from itera.inference import Generation

model = Mock()
model.generate.side_effect = [
    Generation("Return the argument.", 12, 4, "stop", 0.1),
    Generation("def identity(x): return x", 24, 8, "stop", 0.1),
]
task = Task("demo", "def identity(x): pass")
result = run_graph(PLAN_FIRST, task, model, Mock(return_value=Check("passed", 1)))
assert [step.node for step in result.steps] == ["outline", "draft", "check"]
assert result.steps[1].limit == 508
assert result.stop == "passed"
```

## Define a workflow

The first node is the entry. Each node has a unique name, an action and a target. The reserved target `submit` ends the run. To revise once without a second verification, use this graph.

```python
from itera.graph import Graph, Node

workflow = Graph(
    (
        Node("draft", "generate", "check"),
        Node("check", "verify", "submit", on_failure="fix"),
        Node("fix", "revise", "submit"),
    ),
    max_transitions=3,
)
```

- A plan can only come first and must lead to generation. Its default ceiling is 96 tokens, reserving at least one for code. The model sees a bounded excerpt of the plan.
- Generation and revision lead to verification or submission. A fresh generation uses the original task and any plan. Revision also includes the latest source and public feedback.
- Verification submits on success or missing examples. Its failure edge can submit, revise or generate again. Repeating an identical greedy request may repeat the same error.
- The default configuration permits two code attempts, 512 total output tokens including planning, and eight transitions. Each visited node consumes one transition. If a bound prevents the next action, inspect `result.stop` and the last executed step. The latest draft may be unchecked. Without a draft, `result.source` is `None`.

Invalid graphs fail before the first model call. The runner accepts trusted callbacks. For real verification, follow the [sandbox setup and fixture checks](BASELINE.md#reproduction) before supplying `itera.public.public_check`. Keep trace data private because it includes model output. Final grading remains separate.

## Mutating a workflow

[Graph mutations](../src/itera/graph_search.py) operate on a deliberately small family. One edit toggles a planning call before drafting. The other toggles a failure branch between immediate submission and one revision followed by another check. The branch edit updates the edge and revision node together so there is never a dangling edge. Both changes are reversible and preserve the graph's transition and planning limits.

```python
from itera.graph import PLAN_FIRST, RETRY
from itera.graph_search import graph_mutations

planned_retry, single = graph_mutations(RETRY)
assert graph_mutations(planned_retry)[1] == PLAN_FIRST
assert graph_mutations(single)[0] == PLAN_FIRST
```

Each graph has two neighbors. The four immutable graphs can be used as `search_space` with `neighbors=graph_mutations` in [the optimization API](INTEGRATION.md). The caller supplies a trusted agent adapter and evaluator. The graph runner still controls actual code attempts via `Config.attempts`. A graph with a retry edge can stop before reaching it. Custom node names, fresh-generation branches and other noncanonical shapes are rejected to avoid silently deleting user-defined behavior.

## Paired development pilot

We compared two choices in each family on the first ten frozen development tasks. The original loop ran with one attempt or up to two attempts. The graph runner used the same choices after an extra planning call. Each policy checked public examples and submitted its final answer. The planner could use up to 96 of the 512 output tokens allowed per task. Input tokens and model calls were measured separately. Equal configuration counts and output ceilings do not guarantee equal total cost.

The [runner](../benchmarks/graph_pilot.py) uses the pinned model, greedy decoding and single-fence extraction. Its report header records the default configuration. Policies ending in `single` override attempts to one. The graph descriptions for the two linear controls represent their equivalent workflows. The actual controls call `solve`. We collected all 40 submissions before private grading. Within each family, compare solves first, then total tokens, then public checks. Keep the retry policy on exact ties. This pilot is separate from the frozen 12-candidate search.

### Results

| Workflow | Solved | Model calls | Input tokens | Output tokens | Public checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear, one attempt | 7/10 | 10 | 1,809 | 1,719 | 10 |
| Linear, retry allowed | 7/10 | 12 | 2,568 | 2,196 | 12 |
| Plan, one attempt | 2/10 | 20 | 4,363 | 2,106 | 10 |
| Plan, retry allowed | 4/10 | 27 | 7,302 | 2,931 | 17 |

The linear one-attempt policy won its tie on token use. In the planned family, retrying recovered HumanEval/54 and HumanEval/136. The planned retry workflow solved HumanEval/54 where both linear policies failed, but lost four tasks the linear policies solved. These ten development examples are too few to conclude that planning generally hurts. Keep the existing search space unchanged.

[Task-level measurements](../benchmarks/graph-pilot.jsonl) · [Replayed scores and decisions](../benchmarks/graph-comparison.json)

### Reproduction

Replay the saved scores without Docker or a model.

```bash
uv run --locked python benchmarks/compare_graphs.py
```

For fresh measurements, follow the [verified setup](BASELINE.md#reproduction) on Apple silicon and review the [execution boundary](BASELINE.md#execution-boundary). Stop if any isolation check skips or fails. With the verified archive in a fresh ignored directory, run from the repository root.

```bash
.venv/bin/python benchmarks/graph_pilot.py "$run/tasks.gz" "$run/graph-private.jsonl" "$run/graph-pilot.jsonl"
```

The first output contains model answers and public feedback. Keep it local. The second contains hashes, token counts, timings and outcomes. Never substitute a partial report for the complete comparison.
