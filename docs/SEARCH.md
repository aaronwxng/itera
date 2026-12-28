# Development search v1

## Frozen rules

Use the same ordered 100 HumanEval+ development tasks for every candidate, the pinned greedy model and the single-fence extraction rule. Validation and held-out scores never enter the search. Accept a neighbor only if it improves the first differing metric below.

1. Maximize the number of tasks passing all tests.
2. Minimize total prompt plus generated tokens, including retries.
3. Minimize public verification calls.

Keep the incumbent on an exact tie. Treat one extra solve as more important than any token savings. Equal weighting of prompt and generated tokens is a simple accounting choice. They can have different costs. Latency and private grading work are excluded from selection. Reject incomplete reports and infrastructure failures before ranking. This is an exploratory rule for a fixed development set. A one-task difference can reflect noise.

Start at the manual policy. Visit [single-setting mutations](../src/itera/search.py) in frozen candidate order. Accept the first strict improvement and restart from it. Cache each score for the run. The budget is four distinct configurations including the seed, a third of the search space. At the limit, cached comparisons remain free. Stop before requesting an unseen score or when no neighbor improves the incumbent. Order can change the result, and strict improvement cannot cross a plateau.

## Recorded decisions

| Evaluation index | Strategy | Solved | Input | Output | Public checks |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Manual agent | 65 | 23,583 | 19,504 | 115 |
| 1 | One attempt with verification | 65 | 17,896 | 16,513 | 100 |
| 2 | One attempt without verification | 65 | 17,896 | 16,513 | 0 |
| 3 | One attempt without verification, 256-token cap | 55 | 17,896 | 15,253 | 0 |

The first move saved 8,678 tokens at equal correctness. The second eliminated 100 redundant checks. Returning to policy 1 would add those checks back. Policy 3 saved another 1,260 tokens but lost ten solves, so the search rejected it. Policy 2 is a local optimum. The other eight candidates remain unranked.

## Replay and provenance

After [setup](DEVELOPMENT.md), run from the repository root.

```bash
uv run --locked python benchmarks/replay.py
```

The command rebuilds the [decision trace](../benchmarks/hillclimb.json) from recorded development data without model inference or Docker. The indices refer to evaluation order. The [report tests](../tests/test_reports.py) compare all scores, decisions, the winner and the stopping reason.

These four scores reuse measurements. They are not four independent benchmark runs.

- The [manual report](../benchmarks/manual.jsonl) supplies the seed. Each first answer hash and token count matches the [direct diagnostic](../benchmarks/fence-diagnostic.jsonl). With only one attempt, public verification cannot alter the submission. Policy 1 therefore combines those first checks with the direct grades. Policy 2 uses the same grades without checks.
- Policy 3 reuses 84 greedy responses that stopped below 256 tokens. This assumes changing the maximum length leaves earlier greedy decoding unchanged. The [cap experiment](../benchmarks/capped.jsonl) regenerated and graded the remaining 16 tasks. The new work consumed 4,492 prompt tokens, 4,096 output tokens, 34.70 seconds of summed request latency and 8.61 seconds of grading. Replay itself makes no model calls.
- To repeat the cap experiment, follow the [Docker checks and archive setup](BASELINE.md#reproduction). With all fixtures passing, run `.venv/bin/python benchmarks/capped.py "$run/tasks.gz" "$run/capped-private.jsonl" "$run/capped.jsonl"`. The private file contains submissions. Compare the fresh report with the repository copy. The runner verifies the dataset and executes submissions in the existing sandbox.

The starting results were already known when the objective was chosen. No accuracy gain or generalization claim follows from this development search. A comparison with exhaustive search is the next experiment.
