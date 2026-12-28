# Development search v1

## Frozen rules

Use the same ordered 100 HumanEval+ development tasks for every candidate, the pinned greedy model and the single-fence extraction rule. Validation and held-out scores never enter the search. Accept a neighbor only if it improves the first differing metric below.

1. Maximize the number of tasks passing all tests.
2. Minimize total prompt plus generated tokens, including retries.
3. Minimize public verification calls.

Keep the incumbent on an exact tie. Treat one extra solve as more important than any token savings. Equal weighting of prompt and generated tokens is a simple accounting choice. They can have different costs. Latency and private grading work are excluded from selection. Reject incomplete reports and infrastructure failures before ranking. This is an exploratory rule for a fixed development set. A one-task difference can reflect noise.

Start at the manual policy. Visit [single-setting mutations](../src/itera/search.py) in frozen candidate order. Accept the first strict improvement and restart from it. Cache each score for the run. The budget is four distinct configurations including the seed, a third of the search space. At the limit, cached comparisons remain free. Stop before requesting an unseen score or when no neighbor improves the incumbent. Order can change the result, and strict improvement cannot cross a plateau.
