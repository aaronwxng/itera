"""Adapters for trusted local Python integrations."""

from collections.abc import Callable, Mapping
from typing import Any


def adapt(factory: Callable[..., Any], *, method: str = "invoke"):
    """Build a fresh configured client per case and call its named method."""

    def agent(value, settings: Mapping):
        client = factory(**settings)
        return getattr(client, method)(value)

    return agent
