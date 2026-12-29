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

The starting results were already known when the objective was chosen. No accuracy gain or generalization claim follows from this development search.

## Exhaustive comparison

The [comparison](../benchmarks/comparison.json) uses **candidate indices** in the frozen [search space](../src/itera/search.py). The earlier hillclimb trace uses visit order. In candidate indices the hillclimber starts at 2, then visits 1, 0 and 6. Exhaustive search visits 0 through 11 and retains the earlier candidate on exact ties. Its first four evaluations give an equal-count comparison. Equal counts need not mean equal compute, and the prefix includes direct generation by construction.

### Results on the development split

**Both searches selected candidate 0**, a single 512-token attempt without public verification. It solved 65/100. All six policies with a 512-token call cap tied on correctness. Candidate 0 beat candidate 1 on fewer checks and the four retry policies on fewer tokens. This establishes the optimum for these recorded scores under the frozen ordering only.

| Method | Configurations | Logical input + output tokens | Public checks | Winner |
| --- | ---: | ---: | ---: | ---: |
| Hillclimb | 4 | 145,054 | 215 | 0 |
| First four in enumeration order | 4 | 154,098 | 330 | 0 |
| Full enumeration | 12 | 515,559 | 1,176 | 0 |

The full enumeration started with the winner and rejected each later candidate. This ordering makes the equal-count comparison favorable to enumeration. Hillclimbing reached the same choice after two accepted changes. The four-configuration search could have missed better policies elsewhere. One search space and development split cannot establish a general advantage for either method.

| Candidate | Per-call tokens | Policy | History characters | Solved |
| ---: | ---: | --- | ---: | ---: |
| 0 | 512 | Direct | — | 65 |
| 1 | 512 | Check only | — | 65 |
| 2 | 512 | Manual revision | 3,000 | 65 |
| 3 | 512 | Manual revision | 512 | 65 |
| 4 | 512 | Diagnose then revise | 3,000 | 65 |
| 5 | 512 | Diagnose then revise | 512 | 65 |
| 6 | 256 | Direct | — | 55 |
| 7 | 256 | Check only | — | 55 |
| 8 | 256 | Manual revision | 3,000 | 55 |
| 9 | 256 | Manual revision | 512 | 59 |
| 10 | 256 | Diagnose then revise | 3,000 | 55 |
| 11 | 256 | Diagnose then revise | 512 | 57 |

Under the 256-token cap, shorter history coincided with higher correctness for both retry prompts. Even the best of those policies solved six fewer tasks than candidate 0. Treat this pattern as exploratory. No validation or held-out tasks were used.

**Additional work for 4.4** amounted to 134 new model calls (57,695 input and 30,478 output tokens), 196 public checks and 75 new private grades. The logical totals above count all work as if each strategy ran independently. They do not measure wall-clock speedup.

### Reproduce the comparison

Replay all recorded scores without a model or Docker from the repository root.

```bash
uv run --locked python benchmarks/compare.py
```

For new inference, use the [verified Docker setup](BASELINE.md#reproduction) and [execution boundary](BASELINE.md#execution-boundary). Prepare the local first-response files using the [manual experiment](AGENT.md#reproduce-on-apple-silicon) and cap experiment above. The collector expects the private cap trace at `$run/capped.jsonl`. To avoid overwriting the public cap report, use these commands in a fresh directory after the archive and manual generation steps.

```bash
.venv/bin/python benchmarks/capped.py "$run/tasks.gz" "$run/capped.jsonl" "$run/cap-report.jsonl"
.venv/bin/python benchmarks/collect.py "$run" "$run/exhaustive-private.jsonl"
.venv/bin/python benchmarks/grade_search.py "$run/tasks.gz" "$run/exhaustive-private.jsonl" "$run/exhaustive.jsonl"
```

The collector checks first-response hashes and usage against the published manual and cap reports. If a new generation differs, stop and rebuild a consistent experiment before combining results. Reuse assumes greedy outputs are stable for identical requests and grades are stable for identical submissions. Resource-sensitive outcomes can vary across machines.

The [additional traces](../benchmarks/exhaustive.jsonl) cover eight policies on 100 development tasks. First calls reuse the prior responses. Within a task, identical revision prompts with identical token limits share one generation. Identical extracted source shares a public check. Once the complete trace closes, the grader reuses outcomes keyed by task and raw answer hash. It grades previously unseen answers in separate Docker containers. The comparison charges each policy for its full logical usage even when work is shared. Incremental cost counts only fresh work for these eight policies and excludes earlier measurements.
