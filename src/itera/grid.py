"""Finite named settings for small deterministic searches."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from math import isfinite, prod

type Scalar = str | int | float | bool | None


@dataclass(frozen=True)
class Settings(Mapping[str, Scalar]):
    pairs: tuple[tuple[str, Scalar], ...]

    def __getitem__(self, key):
        for name, value in self.pairs:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self):
        return (name for name, _ in self.pairs)

    def __len__(self):
        return len(self.pairs)


class Grid:
    """Iterate in declaration order or visit one-setting edits."""

    def __init__(self, choices: Mapping[str, Sequence[Scalar]]):
        if not choices:
            raise ValueError("Grid cannot be empty")
        axes = []
        for key, values in choices.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Expected a nonempty parameter name")
            if not isinstance(values, (tuple, list)) or not values:
                raise ValueError("Expected a nonempty list or tuple of choices")
            for value in values:
                if type(value) not in (str, int, float, bool, type(None)) or (
                    type(value) is float and not isfinite(value)
                ):
                    raise ValueError("Expected finite JSON scalars")
            if len(set(values)) != len(values):
                raise ValueError("Duplicate choices")
            axes.append(tuple((key, value) for value in values))
        self._axes = tuple(axes)

    def __len__(self):
        return prod(map(len, self._axes))

    def __iter__(self):
        return (Settings(pairs) for pairs in product(*self._axes))

    def neighbors(self, current: Settings):
        if len(current) != len(self._axes) or any(
            pair not in axis for pair, axis in zip(current.pairs, self._axes)
        ):
            raise ValueError("Settings outside this grid")
        for i, axis in enumerate(self._axes):
            for pair in axis:
                if pair != current.pairs[i]:
                    yield Settings((*current.pairs[:i], pair, *current.pairs[i + 1 :]))
