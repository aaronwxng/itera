# Sequential sandbox baseline

On an Apple M1 Pro with Docker Engine 29.4.2, 100 sequential development submissions took **40.25 seconds**, or **2.48 attempts/s**. Startup through worker readiness and forced removal together accounted for 61.2% of summed container wall time. That makes overlapping independent containers worth testing. These measurements do not establish a Python bottleneck or predict a concurrency speedup.

[Raw observations](../benchmarks/sandbox-m1.json) · [Runner](../benchmarks/profile_sandbox.py) · [Summary code](../src/itera/profiling.py)

| Phase | Mean | Median | p95 | p99 |
| --- | ---: | ---: | ---: | ---: |
| Launch to first output | 199.85 ms | 193.03 ms | 230.66 ms | 287.46 ms |
| Worker execution | 121.31 ms | 1.04 ms | 526.03 ms | 2,029.95 ms |
| Container removal | 45.66 ms | 39.21 ms | 76.48 ms | 78.11 ms |
| Full container lifecycle | 401.37 ms | 282.62 ms | 795.22 ms | 2,292.31 ms |

The slowest submission, HumanEval/39, took 5.39 seconds. Percentiles use nearest rank, so p99 is the second slowest observation here. Do not sum per-phase percentiles. The 61.2% share uses the ratio of summed phase times to summed lifecycle times.

## Measurement boundaries

- The host times Docker CLI launch through receipt of a flushed marker sent after Python starts and before the worker reads its submission. This includes CLI and VM communication, interpreter startup and delivery of the marker. Removal times the separate Docker removal command. Total time includes container shutdown and output transfer too. The host and container use separate monotonic clocks. Phase measurements are approximate and not an exact partition.
- Worker execution covers source loading, function calls and result encoding, excluding input parsing and final JSON serialization. CPU time is process CPU time during that interval. Summed CPU time divided by summed execution wall time was 99.5% of one core. This excludes the Docker daemon, other processes and time spent waiting for containers. Median worker peak resident memory was 19.3 MiB, maximum 78.1 MiB. Linux reports process high-water RSS in KiB, including interpreter memory.
- One controlled warm-up is recorded separately. Batch throughput includes the submission loop and response parsing, excluding archive preparation, warm-up and report writing. All 100 workers returned metrics. Of these, 87 returned lists, seven had runtime errors and six had invalid source. Returned values were discarded without correctness grading. Failures count toward throughput. Missing worker observations are excluded from their individual distributions.
- The runner checks the dataset hash, development order and every final raw response hash against the saved manual report. It runs each submission once with all base and additional inputs. There is no inference, reference execution, public verification or private comparison in this measurement. The earlier 79.06-second grading total includes reference work and is not a comparable timing.
- This is a single instrumented run on one laptop. The readiness marker and extra metadata introduce overhead and share the output cap. Worker telemetry is self-reported by a process running untrusted source. A candidate could corrupt it. Use host limits for enforcement and keep profiling separate from scoring.

## Reproduce

Follow the [baseline setup and sandbox verification](BASELINE.md#reproduction) and read the [execution boundary](BASELINE.md#execution-boundary). Stop if any Docker fixtures skip or fail. Use the original local manual generation trace or [regenerate it](AGENT.md#reproduce-on-apple-silicon). The runner rejects different answers to protect comparability. Keep both the dataset and generated source in the ignored local directory.

```bash
.venv/bin/python benchmarks/profile_sandbox.py "$run/tasks.gz" "$run/manual.jsonl" "$run/profile.json"
```

The output path must be new. To check the saved summary without Docker or generated code, run `uv run --locked pytest tests/test_profiling.py`.
