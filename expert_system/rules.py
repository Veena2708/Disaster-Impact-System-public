"""Rule-based educational preparedness prompts, not emergency instructions."""

BASE_GUIDANCE = {
    "High": "Explore how a high-severity hypothetical scenario could be discussed in a preparedness exercise.",
    "Medium": "Explore planning considerations for a medium-severity hypothetical scenario.",
    "Low": "Explore planning considerations for a low-severity hypothetical scenario. This is not a safety assurance.",
}
PROXIMITY_LABELS = {
    "in_zone": "Hypothetical in-zone observer",
    "nearby": "Hypothetical nearby observer",
    "monitoring": "Hypothetical remote observer",
}
PROXIMITY_PROMPTS = {
    "in_zone": "Discuss communication and preparedness needs for people in the scenario area.",
    "nearby": "Discuss how nearby communities could receive verified information.",
    "monitoring": "Discuss how remote observers could distinguish verified reports from simulations.",
}


def get_action(severity, proximity="in_zone"):
    severity = severity.capitalize()
    if severity not in BASE_GUIDANCE or proximity not in PROXIMITY_LABELS:
        raise ValueError("Unsupported scenario guidance")
    return {
        "risk": severity.upper(),
        "message": BASE_GUIDANCE[severity],
        "action": "For real events, follow official advisories; do not act on this simulation.",
        "steps": [PROXIMITY_PROMPTS[proximity], "Review the scenario assumptions and uncertainty.",
                  "Treat all simulated outputs as educational, not confirmed conditions."],
        "proximity": PROXIMITY_LABELS[proximity],
    }
