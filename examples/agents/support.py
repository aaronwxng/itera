"""Route an upstream classifier's prediction or escalate for human review."""


def agent(ticket, settings):
    if settings["review_flags"] and ticket["flagged"]:
        return "human"
    if ticket["confidence"] < settings["threshold"]:
        return "human"
    return ticket["queue"]
