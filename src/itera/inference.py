"""Single-turn generation. Importing this module never loads weights."""

from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

MODEL_ID = "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit"
REVISION = "b3252a2f97102b1fb1571fec2c9b27219a8536be"


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    output_tokens: int
    finish_reason: str
    latency_s: float
    peak_memory_gb: float | None = None

    @property
    def tokens_per_second(self) -> float:
        """Output tokens per second including prompt processing."""
        return self.output_tokens / self.latency_s


class Inference(Protocol):
    def generate(self, prompt: str, *, max_tokens: int) -> Generation: ...


class MLXInference:
    """Load once and reuse sequentially. MLX peak counters are process-wide."""

    def __init__(self) -> None:
        try:
            import mlx.core as mx
            from mlx_lm import load, stream_generate
        except ModuleNotFoundError as exc:
            if exc.name not in {"mlx", "mlx.core", "mlx_lm"}:
                raise
            raise RuntimeError(
                "MLX requires Apple silicon and macOS. Run uv sync --locked --extra mlx."
            ) from exc

        self._mx = mx
        self._stream = stream_generate
        self._model, self._tokenizer, config = load(
            MODEL_ID, revision=REVISION, return_config=True, trust_remote_code=False
        )
        self.context_limit = config["max_position_embeddings"]

    def generate(self, prompt: str, *, max_tokens: int) -> Generation:
        if not prompt.strip():
            raise ValueError("Prompt cannot be blank")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")

        started = perf_counter()
        tokens = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if len(tokens) + max_tokens > self.context_limit:
            raise ValueError(
                f"{len(tokens)} prompt + {max_tokens} output tokens "
                f"exceed context limit {self.context_limit}"
            )

        self._mx.reset_peak_memory()
        parts = []
        last = None
        for chunk in self._stream(
            self._model, self._tokenizer, prompt=tokens, max_tokens=max_tokens
        ):
            parts.append(chunk.text)
            last = chunk
        if last is None or last.finish_reason is None:
            raise RuntimeError("MLX stream ended without a final response")

        return Generation(
            text="".join(parts),
            prompt_tokens=len(tokens),
            output_tokens=last.generation_tokens,
            finish_reason=last.finish_reason,
            latency_s=perf_counter() - started,
            peak_memory_gb=last.peak_memory,
        )
