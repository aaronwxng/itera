"""Answer questions about a fictional workplace using a tiny directory."""

import re
from functools import cache

from itera.inference import MLXInference

DIRECTORY = (
    "Printing is in Cedar.",
    "Parking is in Maple.",
    "Shipping is in Willow.",
    "Catering is in Aspen.",
    "Payroll is in Birch.",
    "Training is in Pine.",
)
ALIASES = {
    "printer": "printing",
    "car": "parking",
    "parcels": "shipping",
    "food": "catering",
    "wages": "payroll",
    "courses": "training",
}
model = cache(MLXInference)


def agent(question, settings):
    words = set(re.findall("[a-z]+", question.lower()))
    if settings["expand"]:
        words.update(ALIASES[w] for w in words & ALIASES.keys())
    ranked = sorted(
        DIRECTORY, key=lambda line: len(words & set(line.lower().split())), reverse=True
    )
    context = "\n".join(ranked[: settings["documents"]])
    prompt = f"{context}\n{question}\nReply with only the building name, one word."
    return model().generate(prompt, max_tokens=12).text


def evaluator(answer, expected):
    return answer.strip().rstrip(".").casefold() == expected.casefold()
