"""Tune the escalation threshold of a ticket router using synthetic examples."""

from operator import eq

import itera

# A trusted upstream classifier supplies a queue and confidence for each ticket.
tickets = [
    itera.Example(("billing", 0.95), "billing"),
    itera.Example(("account", 0.75), "account"),
    itera.Example(("billing", 0.55), "human"),
    itera.Example(("account", 0.35), "human"),
]


def route(prediction, threshold):
    queue, confidence = prediction
    return queue if confidence >= threshold else "human"


if __name__ == "__main__":
    result = itera.optimize(
        agent=route,
        benchmark=tickets,
        evaluator=eq,
        search_space=[0.4, 0.6, 0.8],
        budget=3,
    )
    print(
        f"Threshold {result.best_config}, development accuracy {result.best_score:.0%}"
    )
    print(result.scores)
