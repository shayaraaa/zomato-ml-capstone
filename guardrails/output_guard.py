"""Output guardrail: mask personal data and remove links that are not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"help.fooddash.example", "fooddash.example"}

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")          # 16-digit card-like numbers
PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")      # 10-digit Indian mobile numbers
URL = re.compile(r"(?:https?://|www\.)[^\s)\]>\"']+", re.I)


def _allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return host.lower() in ALLOWED_DOMAINS


def guard_output(text):
    """Return (clean_text, actions). Cards are masked before phones so a card is never read as a phone."""
    actions = []

    def _url(m):
        if _allowed(m.group(0)):
            return m.group(0)
        actions.append("removed_link")
        return "[link removed]"

    text = URL.sub(_url, text)
    for pattern, label in [(EMAIL, "email"), (CARD, "card"), (PHONE, "phone")]:
        text, n = pattern.subn(f"[{label} masked]", text)
        actions += [f"masked_{label}"] * n
    return text, actions
