# Manual agent experiment

## Question

Given the same 512 generated tokens per problem, does revising an answer after a failed public check solve more development tasks than submitting the first attempt? This comparison holds the output ceiling fixed. A second prompt and an extra tool call consume additional resources. Total compute can differ.

## Result

**Both strategies solved the same 65 of 100 development tasks.** The 15 revisions changed six failure categories but rescued no tasks. Of the 48 submissions that passed public checks, 43 passed the full suite. Another 22 of 36 callable-only submissions passed. Five apparent public successes failed private tests, so public verification alone cannot replace independent grading.

[Per-task report](../benchmarks/manual.jsonl) · [Direct comparison](../benchmarks/fence-diagnostic.jsonl)

The final grader spent 79.06 seconds across the manual submissions. Outcomes were 65 passes, 20 base mismatches, two additional-test mismatches, seven runtime errors and six invalid submissions. This single development run provides no held-out estimate. The earlier raw 0/100 result used a different extraction rule and is excluded from the comparison.

## Strategy fixed before generation

1. Use the [same instruction](../src/itera/baseline.py), pinned Qwen2.5-Coder 1.5B Instruct model and greedy decoding as direct generation. Remove one complete outer Python Markdown fence for both public checks and final grading. Leave incomplete blocks, multiple blocks and surrounding prose untouched.
2. Select the last function definition in the pinned public prompt. Parse ordinary doctest examples and simple equality or arrow examples with literal scalar and flat list arguments and results. Skip unsupported expressions, including calls to other functions. The [public tool](../src/itera/public.py) parses trusted prompt data only. It never evaluates instructions from a submission on the host.
3. Run the function against those arguments in one disposable container. Compare outputs on the host. Stop on a public pass. If no examples are supported, check that the module loads and defines a callable, then stop with `no_examples`. This tells us nothing about functional correctness.
4. On failure, allow one revision if tokens remain. Include the task, up to 3,000 characters of the latest source and up to 512 characters of feedback. For mismatches, feedback describes the first failing public example and expected value. For other failures, it gives the status. Candidate stdout, private inputs, reference answers and private grades never become tool feedback.
5. Submit the last answer, even if it failed publicly. Only after the entire generation trace is closed does a separate command load the private tests. Infrastructure exceptions stop the run. Keep incomplete traces for diagnosis and exclude them from reported scores.

The [runtime](../src/itera/agent.py) accepts a generation backend, a callable verification tool and an immutable configuration. Changing the instruction, revision prompt, attempt count, per-call limit, cumulative output budget, context length or verification flag requires no new control flow. Every iteration consumes an attempt even when no tokens are returned. The inference adapter checks the context window before generation. Exceeding it aborts the run.

## Reproduce on Apple silicon

Follow the [baseline setup and Docker checks](BASELINE.md#reproduction) through the fixture tests. Read the [execution boundary](BASELINE.md#execution-boundary) before continuing. Use a fresh directory with the verified archive at `$run/tasks.gz`. The manual runner executes untrusted code during public verification. Stop if Docker checks skip or fail.

```bash
.venv/bin/python benchmarks/manual.py "$run/tasks.gz" "$run/manual.jsonl"
.venv/bin/python benchmarks/grade_manual.py "$run/tasks.gz" "$run/manual.jsonl" "$run/results.jsonl"
```

For a smaller smoke test, add `--pilot` to the first command and use fresh paths for both files. This selects the first ten development tasks. The full run uses 100 in frozen order. Neither command samples validation or held-out tasks.

The local generation trace contains source and feedback. Keep it under the ignored `.local-runs/` directory. The published report includes hash and usage data per call, check counts and outcomes, elapsed times, stopping reasons and final grades. The base commit identifies the checkout before implementation. File hashes capture the scripts actually used. The count of turns equals the number of model calls and, for this configuration, public verification calls.

## Observed behavior

The parser recognized 156 examples across 63 prompts. The first answers on 48 tasks passed the public examples. On another 36 tasks the submission loaded but there were no supported examples. One response exhausted all 512 tokens on invalid source. The remaining 15 tasks triggered one revision apiece.

None of those revisions passed public verification. Six repeated the original response byte for byte. Five reached the remaining output limit and produced invalid source. The other four changed the answer but failed again. For example, HumanEval/108 spent 188 tokens on the first answer, failed a public example and used the remaining 324 tokens on an incomplete revision. This suggests testing whether a retry is worth starting when little budget remains.

| Development run | Model calls | Public checks | Input tokens | Output tokens | Model time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct generation with single-fence extraction | 100 | 0 | 17,896 | 16,513 | 142.59 s |
| Manual agent | 115 | 115 | 23,583 | 19,504 | 172.05 s |

All 100 first-response hashes matched the earlier [direct-generation diagnostic](../benchmarks/fence-diagnostic.jsonl). The manual agent used 5,687 more input tokens and 2,991 more output tokens. Public verification took 41.89 seconds in total. Model times sum request latencies and exclude loading. Timings describe two separate runs on one M1 Pro.
