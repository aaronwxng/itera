# Itera final experiment

**Direct generation used 31.7% fewer tokens than the manual agent across 32 held-out tasks. All three policies solved the same 19 of 31 gradable tasks.** Search rediscovered the simple baseline. It found no correctness improvement over direct generation.

| Policy | Solved | Input | Output | Total tokens | Public checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct (selected) | 19/31 | 5,782 | 5,668 | 11,450 | 0 |
| Manual revision | 19/31 | 9,177 | 7,596 | 16,773 | 41 |
| Fresh retry | 19/31 | 7,282 | 7,277 | 14,559 | 41 |

### What the result supports

The 20.1% development token savings persisted in direction on the final split. The [paired comparison](../benchmarks/final-summary.json) shows zero gains or losses on graded tasks. The official HumanEval/100 reference exceeded the 4 MiB output limit. We stopped and regraded the frozen answers excluding this case from correctness only. Direct and fresh had identical answer hashes there. Manual differed. Each policy therefore solved 19–20 of 32 and the direct versus manual difference could be −1, 0 or +1.

For 19/31 the marginal 95% Wilson interval is 43.8–76.3%. It describes sampling uncertainty under a binomial model, and does not establish equivalence. Missing grades may favor smaller outputs. The benchmark is public and may overlap training data. This single greedy run on one small model uses Itera's grader. It cannot establish run-to-run variability, official leaderboard performance or gains on arbitrary agents. The final tasks are now public evaluation evidence and should stay out of future tuning.

### Which components mattered?

The [ablation](../benchmarks/ablation.json) removes revision while keeping the first check. This saves 5,323 tokens and nine checks. Seven wrong examples, one invalid source and one resource failure triggered retries. None changed a graded pass/fail result. Dropping the remaining 32 checks saves no tokens because a check without a retry cannot change the answer. Replacing revision with a fresh attempt saved 2,214 tokens but produced no additional graded solves. None of these savings includes search overhead.

## Design and evidence

We froze the [protocol](PROTOCOL.md) in `0d8b3f6` and committed the [selection](../benchmarks/selection.json) in `1fe4df9` before running the final split. The model was MLX Qwen2.5-Coder-1.5B-Instruct in 4-bit precision on an M1 Pro. We used greedy decoding and a shared single-fence extraction rule. The [runner](../benchmarks/final.py) records model revision, archive checksum, Docker image, platform, code and lockfile hashes. The validation commit field records the parent at execution. The script hash identifies the exporter after recovery.

The public checker sees examples parsed from the prompt. Direct generation returns the first answer. Manual can revise once after a failed public check using feedback. The fresh control uses the same trigger and remaining output allowance with a different instruction and no feedback. Both retry policies submit the last answer even if it is worse. All use a 512-token output ceiling. We count prompt and generated tokens equally and charge each strategy for shared work. Token counts do not measure latency, energy or dollars.

### Validation

Both policies solved 23 of 31 gradable tasks. The official reference for HumanEval/130 exceeded sandbox resources. We stopped, retained the original generations and repeated grading with that task explicitly ungraded. Both policies returned the same answer there. Either 23 or 24 solves out of 32 would leave the ordering unchanged. Across all 32 inputs, direct used 11,193 tokens and manual used 14,220 with five revisions. The frozen tie-break selected direct. See the [validation trace](../benchmarks/validation.json).

### Cost of finding the policy

On 100 development tasks the four-policy hillclimb consumed 145,054 logical tokens and 215 checks. The first four policies in grid order consumed 154,098 and 330 checks. The complete twelve-policy scan consumed 515,559 and 1,176 checks. All selected direct. These are alternative search costs, not additive. Cached answers reduced physical work. Extending the original set with eight policies required 134 new generations, 88,173 tokens, 196 checks and 75 grades. See the [search comparison](../benchmarks/comparison.json). These costs exclude validation and final evaluation.

## Reproduction

From the repository root after `uv sync --locked`, replay the committed evidence without a GPU or Docker.

```bash
.venv/bin/python benchmarks/select_policy.py | cmp - benchmarks/selection.json
.venv/bin/python benchmarks/final_report.py | cmp - benchmarks/final-summary.json
.venv/bin/python benchmarks/ablate.py | cmp - benchmarks/ablation.json
.venv/bin/python benchmarks/compare.py | cmp - benchmarks/comparison.json
```

For new generations use Apple silicon, install the locked MLX extra, cache the model and follow the [archive and Docker verification steps](BASELINE.md#reproduction). Review the [isolation limits](BASELINE.md#execution-boundary) before running any submissions. Keep the original selection fixed. Use a fresh ignored directory with the verified archive at `$run/tasks.gz`.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python benchmarks/final.py "$run/tasks.gz" validation "$run/validation-private.jsonl" "$run/validation.json"
HF_HUB_OFFLINE=1 .venv/bin/python benchmarks/final.py "$run/tasks.gz" held_out "$run/final-private.jsonl" "$run/held-out.json"
# Only after the documented HumanEval/100 reference output_limit error
.venv/bin/python benchmarks/recover_final.py "$run/tasks.gz" "$run/final-private.jsonl" "$run/held-out.json"
```

Compare answer hashes, counts and outcomes. Timings and metadata can differ. Repeats on published tasks are replications, not fresh holdouts.
