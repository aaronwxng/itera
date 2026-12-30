# Bounded evaluation and native-code decision

## Results

Four workers delivered **2.64× sequential throughput** on this workload. All 600 attempts matched the fresh sequential response bytes and the earlier status records. The two runs per setting give a local baseline. There are too few repetitions to estimate variability reliably.

| Workers | Batch times (s) | Attempts/s | Mean per-run p95 (s) | Largest worker RSS (MiB) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 41.32, 39.53 | 2.47 | 0.75 | 78.4 | 1.00× |
| 2 | 24.11, 23.10 | 4.24 | 0.95 | 78.5 | 1.71× |
| 4 | 15.73, 14.92 | 6.52 | 1.14 | 78.3 | 2.64× |

The trade-off is higher per-container tail latency. Four workers suit offline batches here. Keep one as the default on unknown hosts. A [separate four-worker grading run](../benchmarks/parallel-4.jsonl) matched all 100 [direct diagnostic grades](../benchmarks/fence-diagnostic.jsonl) in order, including failure categories and 65 passes. No full-grading speedup was measured.

## 6.3 Native-code decision

| Workers | Mean parent CPU seconds | Parent CPU as % of one core | Mean Docker CLI CPU seconds |
| ---: | ---: | ---: | ---: |
| 1 | 0.432 | 1.07% | 4.313 |
| 2 | 0.479 | 2.03% | 4.478 |
| 4 | 0.504 | 3.29% | 4.510 |

Python's process clock includes all parent threads, native library work and system calls charged to that process. Child CPU is the change in user plus system CPU time for reaped host subprocesses during the batch. It excludes daemon and guest CPU. CPU times overlap with wall time. These ratios measure utilization, not potential speedup.

Defer the C++ scheduler. The parent averaged only 0.50 CPU seconds per 15.33-second four-worker batch. A native rewrite would add a compiler toolchain and integration work while retaining Docker process launches and waits. No C++ implementation was timed. Revisit if profiling shows saturated host compute, or test process-launch overhead directly with a controlled experiment. Neither the earlier worker CPU utilization nor these host measurements establish a language performance ranking.

## Method

The [batch scheduler](../src/itera/batch.py) runs independent host callbacks in a thread pool. Threads can overlap waits for Docker without copying the dataset into Python worker processes. At most four jobs are outstanding, with a new job admitted when any finishes. Results are returned in input order. The parallel path retains completed results until the batch succeeds. On an infrastructure exception it stops feeding the queue, cancels pending futures and waits for running jobs to clean up before propagating the error. A candidate failure is an ordinary task outcome.

The [scaling benchmark](../benchmarks/scaling.py) ran the same 100 saved manual submissions as the [sequential profile](PROFILING.md) on an Apple M1 Pro with Docker Engine 29.4.2, eight VM CPUs and approximately 7.75 GiB of VM RAM. After one warm-up, the fixed order was 1, 2, 4, 4, 2, 1 workers. This gives each worker count two observations and balances its position in the sequence. The speedup denominator is the mean wall time for that worker count. The numerator is the fresh one-worker mean.

Each submission gets its own container. Four simultaneous containers can consume four CPU cores, 1 GiB aggregate container memory and 64 processes under the existing limits. Host, CLI and VM overhead are additional. Peak worker RSS is the largest individual reading, not concurrent memory usage. MLX inference remains sequential.

The host compares response bytes after excluding telemetry. Task order and statuses must also agree with the earlier profile. Private answers and response digests are excluded from the published data. This benchmark includes Docker startup and cleanup, submission execution and parsing. It excludes inference, reference execution and grade comparison. The runner verifies that no new Itera containers remain after each pass.

## Reproduction

Review the [execution boundary](BASELINE.md#execution-boundary) and repeat the [profiling prerequisites](PROFILING.md#reproduce), including the Docker checks. Stop if any sandbox fixtures fail or skip. Run without other Itera workloads and keep traces in an ignored directory.

```bash
.venv/bin/python benchmarks/scaling.py "$run/tasks.gz" "$run/manual.jsonl" "$run/scaling.jsonl"
.venv/bin/python benchmarks/scaling_report.py "$run/scaling.jsonl"
```

To summarize the [saved measurements](../benchmarks/scaling-m1.jsonl) without Docker or private data, run `uv run --locked python benchmarks/scaling_report.py`.

For direct-generation grading, the default is one worker. Use the [full baseline generation trace](BASELINE.md#reproduction) for the following command. It runs reference and candidate programs serially within each task, with at most four tasks in flight.

```bash
.venv/bin/python benchmarks/grade.py "$run/tasks.gz" "$run/full.jsonl" "$run/parallel.jsonl" --diagnostic --workers 4
```

Use a fresh output path. The sequential grader streams each result immediately. The parallel grader writes ordered results after all jobs finish. Neither provides checkpoint recovery.
