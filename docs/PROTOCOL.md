# Final comparison protocol

Freeze before validation. Use the original checksum-pinned HumanEval+ archive, split manifest, pinned 4-bit Qwen, greedy decoding, direct instruction, single Python fence extraction and Docker grader. Use one run per task. No random sampling or private feedback. Stop on infrastructure failures. Keep raw traces local.

1. On 32 validation tasks compare the development search winner (direct) and starting policy (manual). Select by most private passes, then fewest total prompt plus generated tokens, then direct. Freeze the result before opening the last 32. No other candidates or tuning.
2. Report both on the final 32 in manifest order. The selected policy aliases its measured arm. Reuse identical first generations and identical final grades. Manual uses the default public check and at most one revision. Direct takes the first answer without checks. Only the last submission counts.
3. Include a budget-matched control on the final split. Whenever manual revises, retry from the original prompt plus “Solve independently using a different approach.” without the previous answer or feedback. Use the same remaining allowance and final public check. Both get at most two calls and 512 generated tokens total. This matches opportunities and output ceilings, not realized FLOPs or prompt lengths.
4. Ablate revision by retaining only the first public check, then remove verification to obtain direct. Compare paired gains/losses, check counts and logical input/output costs. Report development search cost separately. Use 95% Wilson intervals for marginal solve proportions. These describe small-sample uncertainty, not training contamination or hardware variation.

## Validation exception recorded before final evaluation

The first grading run stopped on the official HumanEval/130 reference with resource_or_kill. Its extra cases request over ten million list elements in one batch. Retain the original 32 generations and costs, regrade the other 31, and record this one missing outcome explicitly. Both policies submitted the identical first response with no retry, so either possible grade changes both solved counts equally. Abort if their submissions diverge. No other exceptions permitted.

## Final grading deviation

After selection and generation, grading stopped on the HumanEval/100 reference with output_limit. One input alone requests one million list elements. The [recovery driver](../benchmarks/recover_final.py) regrades the unchanged local trace with only this reference explicitly missing. This exception was unplanned. It supersedes the earlier no-exceptions rule. Report 31 graded pairs, bounds for 32 and costs for all 32. Never treat a missing reference as a candidate failure.
