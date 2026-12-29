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
