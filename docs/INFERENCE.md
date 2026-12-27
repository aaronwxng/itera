# Local inference on Apple silicon

Inference uses learned weights to predict the next token. Itera keeps those weights fixed and returns text and measurements. Run this example in a Python session started with `uv run --locked --extra mlx python`.

```python
from itera.inference import MLXInference

model = MLXInference()
result = model.generate("Explain binary search in one sentence.", max_tokens=64)
print(result.text)
print(result.finish_reason, result.tokens_per_second)
```

Construct the model once. Each call starts a fresh conversation. The first load needs network access unless the exact snapshot is cached. On other platforms, the default installation supports development checks only.

## Why this model?

We compared repository sizes for the MLX community conversions of Qwen2.5-Coder Instruct. The [1.5B snapshot](https://huggingface.co/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit/tree/b3252a2f97102b1fb1571fec2c9b27219a8536be) was about 869 MB and the [3B snapshot](https://huggingface.co/mlx-community/Qwen2.5-Coder-3B-Instruct-4bit/tree/3dd939c621c08e5753d5b89f35a2642cd83b98ca) about 1.74 GB. Only the smaller model was run. Its smaller footprint leaves more of the M1 Pro's shared CPU and GPU memory for other work. We have yet to measure whether its coding ability is suitable for search.

Quantization represents groups of weights with fewer bits. At four bits per weight, 1.5 billion weights would occupy roughly 750 MB before scales, other tensors and metadata. Reduced precision can change predictions. The pinned snapshot includes both model and tokenizer so future comparisons can hold them fixed.

## Follow a request

1. The tokenizer applies the model's chat template, adding role markers and an assistant prefix. Tokens may represent parts of words or punctuation. The benchmark's formatted prompt uses 44 tokens.
2. The adapter reserves space for the full output budget. The benchmark needs 44 + 96 = 140 positions out of 32,768. A larger request that exceeds the limit fails before generation. The configured limit gives no guarantee of available physical memory.
3. During **prefill**, transformer attention combines information from earlier positions in the prompt. The model caches the keys and values used to attend to those positions. For dense attention, the number of prompt position pairs grows quadratically with prompt length.
4. During **decoding**, MLX-LM's default greedy sampler chooses the highest scoring token at each step. Each new token attends to the growing history. For a fixed model, the cache grows linearly with sequence length. A stop token ends the request early. A length cutoff can leave incomplete code.
5. The adapter joins streamed text and reads the final cumulative counts. Adding counts from every chunk would overcount. A stop token can count toward usage without appearing in the text.

## Reproduce the measurement

From the repository root after the [development setup](../README.md), run the following command. Use a new output file to preserve the original measurements.

```bash
uv run --locked --extra mlx python benchmarks/inference.py > /tmp/itera-inference.json
```

For an offline repeat after the packages and snapshot are cached, prefix the command with `HF_HUB_OFFLINE=1 UV_OFFLINE=1`. The [recorded run](../benchmarks/m1-pro.json) used cached weights, Python 3.14.2, MLX 0.33.0 and MLX-LM 0.32.2 on a 16 GB M1 Pro. Use the [script](../benchmarks/inference.py) and lockfile from the same checkout.

| Measurement | Observed |
| --- | ---: |
| Adapter setup including imports and cached model load | 2.317 s |
| First request in this process | 545 ms |
| Five subsequent requests, minimum to maximum | 255–261 ms |
| Median warm request | 257 ms |
| Median warm output tokens per second | 93.28 |
| Highest MLX request peak | 1.053 GB |

Request latency includes chat formatting, tokenization, prefill and generation. Throughput divides output tokens by that latency. The peak is MLX's allocation counter in decimal GB, reset before each generation, including resident model allocations. It excludes other process and system memory. Run sequentially to avoid interference.

All six requests returned identical text with 24 output tokens and a stop signal. The model included Markdown fences even though the prompt requested only a function. This matters for future grading. Preserve the raw text and define an extraction policy before scoring. No generated code was executed. Five warm trials on one short prompt cannot establish general coding accuracy, long-context speed or a performance improvement.
