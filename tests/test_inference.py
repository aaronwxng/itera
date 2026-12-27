import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from itera import inference


@pytest.fixture
def backend(monkeypatch):
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1, 2, 3]
    load = Mock(return_value=("model", tokenizer, {"max_position_embeddings": 5}))
    stream = Mock(
        return_value=[
            SimpleNamespace(text="Hel", finish_reason=None),
            SimpleNamespace(
                text="lo", finish_reason="length", generation_tokens=2, peak_memory=1.2
            ),
        ]
    )
    mx = Mock()
    for name, module in {
        "mlx": SimpleNamespace(core=mx),
        "mlx.core": mx,
        "mlx_lm": SimpleNamespace(load=load, stream_generate=stream),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return inference.MLXInference(), tokenizer, stream


def test_exact_context_budget_and_cumulative_metrics(backend, monkeypatch):
    model, tokenizer, stream = backend
    monkeypatch.setattr(inference, "perf_counter", Mock(side_effect=[1, 1.5]))
    result = model.generate("hi", max_tokens=2)
    stream.assert_called_once_with("model", tokenizer, prompt=[1, 2, 3], max_tokens=2)
    assert result == inference.Generation("Hello", 3, 2, "length", 0.5, 1.2)
    assert result.tokens_per_second == 4


@pytest.mark.parametrize(
    "prompt,limit", [(" ", 1), ("hi", 0), ("hi", -1), ("hi", True), ("hi", 3)]
)
def test_reject_before_generation(backend, prompt, limit):
    model, _, stream = backend
    with pytest.raises(ValueError):
        model.generate(prompt, max_tokens=limit)
    stream.assert_not_called()


def test_empty_stream(backend):
    model, _, stream = backend
    stream.return_value = []
    with pytest.raises(RuntimeError, match="final response"):
        model.generate("hi", max_tokens=1)


def test_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx", None)
    with pytest.raises(RuntimeError, match="--extra mlx"):
        inference.MLXInference()
