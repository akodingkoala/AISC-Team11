"""
Human-readable red flags, posting highlights, and the combined overall verdict.

- check_flags(): the red-flag checklist (patterns from Jacob's feature engineering in features.py).
- highlight(): the posting text with the model's suspicious words and the red-flag matches marked.
- overall_verdict(): one risk level from the model score, the checklist and the company check.
"""

import html
import re

# (checklist label, regex). Matches are case-insensitive.
FLAGS = [
    ("Asks you to pay a fee", r"\b(?:fees?|deposit|registration|pay to|payment required|training cost)\b"),
    ("Moves you off the platform (WhatsApp, Telegram, text)",
     r"whatsapp|telegram|signal app|text me|gmail\.com|yahoo\.com"),
    ("Pressures you to hurry", r"\burgent(?:ly)?\b|immediate(?:ly)? start|apply now|limited (?:spots|slots)|act fast"),
    ("Asks for your SSN or bank details",
     r"\bssn\b|social security|bank (?:details|account|info)|routing number|id card"),
    ("Promises easy money", r"\$\s?\d[\d,]*|\bcash\b|\bearn\b|per week|per day|easy money"),
    ("No experience needed", r"no experience|anyone can|no skills"),
]

LEVELS = ["low", "medium", "high"]


def check_flags(text: str) -> list[dict]:
    """One entry per checklist item: label, hit (bool), example (the first matching text)."""
    out = []
    for label, pattern in FLAGS:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        out.append({"label": label, "hit": bool(m), "example": m.group(0) if m else ""})
    return out


def _word_pattern(phrase: str) -> str:
    """Model features are lowercase words or word pairs with stop words removed,
    so allow up to two small words between the two words of a pair."""
    parts = [re.escape(w) for w in phrase.split()]
    return r"(?:\W+\w+){0,2}?\W+".join(rf"\b{p}\b" for p in parts)


def highlight(text: str, model_words: list[str]) -> str:
    """Return HTML of the posting with model words (pink) and red-flag matches (yellow) marked."""
    tags = [0] * len(text)  # bit 1 = red-flag rule, bit 2 = model word
    for _, pattern in FLAGS:
        for m in re.finditer(pattern, text, flags=re.IGNORECASE):
            for i in range(m.start(), m.end()):
                tags[i] |= 1
    for phrase in model_words:
        for m in re.finditer(_word_pattern(phrase), text, flags=re.IGNORECASE):
            for i in range(m.start(), m.end()):
                tags[i] |= 2
    classes = {1: "hl-f", 2: "hl-m", 3: "hl-mf"}
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and tags[j] == tags[i]:
            j += 1
        chunk = html.escape(text[i:j])
        out.append(f'<mark class="{classes[tags[i]]}">{chunk}</mark>' if tags[i] else chunk)
        i = j
    return "".join(out).replace("\n", "<br>")


def overall_verdict(posting_level: str, flags: list[dict], company_risk: str | None) -> tuple[str, list[str]]:
    """Combine the three checks into one risk level, with plain-English reasons."""
    n_flags = sum(f["hit"] for f in flags)
    level = posting_level
    reasons = [f"The model rated the posting text {posting_level} risk."]

    if n_flags:
        reasons.append(f"{n_flags} of {len(flags)} red-flag checks were triggered.")
    if n_flags >= 3 and level == "low":
        level = "medium"
        reasons.append("Several red flags, so we raised it to at least medium.")

    if company_risk is None:
        reasons.append("The company hasn't been checked yet. Add it in the company check above for a fuller verdict.")
    else:
        reasons.append(f"The company check came back {company_risk} risk.")
        if LEVELS.index(company_risk) > LEVELS.index(level):
            level = company_risk
        if posting_level == "medium" and company_risk == "medium":
            level = "high"
            reasons.append("Both the posting and the company raised concerns, so the overall risk is high.")
    return level, reasons
