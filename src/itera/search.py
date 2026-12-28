"""Deterministic candidates for the first small harness search."""

from dataclasses import replace
from itertools import product

from itera.agent import Config

MANUAL = Config()
REVISION = (
    "Identify the cause of the failed check before rewriting the function. "
    "Return only the complete corrected Python source."
)


def _candidates() -> tuple[Config, ...]:
    configs = []
    for cap in (512, 256):
        base = replace(MANUAL, per_call=cap)
        # Keep inactive settings canonical so each one-shot policy occurs once.
        single = replace(base, attempts=1)
        configs.extend((replace(single, verify=False), single))
        for prompt, history in product(
            (base.revision, REVISION), (base.history_chars, 512)
        ):
            configs.append(replace(base, revision=prompt, history_chars=history))
    return tuple(configs)


CANDIDATES = _candidates()


def mutations(current: Config) -> tuple[Config, ...]:
    """Return valid single-setting changes in stable candidate order."""
    if current not in CANDIDATES:
        raise ValueError("Configuration outside the search space")
    neighbors = []
    for candidate in CANDIDATES:
        differences = (
            current.attempts != candidate.attempts,
            current.per_call != candidate.per_call,
            current.verify != candidate.verify,
            current.revision != candidate.revision,
            current.history_chars != candidate.history_chars,
        )
        if sum(differences) == 1:
            neighbors.append(candidate)
    return tuple(neighbors)
