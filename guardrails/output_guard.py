"""Output guardrail: mask personal data and remove links whose domain is not on the allow-list."""
import re

ALLOWED_DOMAINS = {"support.zomato-demo.example"}      # fictional domain used by the exercise
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")            # sixteen digits, optionally separated
PHONE = re.compile(r"(?<![\d-])(?:\+91[ -]?)?\d{10}(?!\d)")     # ten-digit mobile number
URL = re.compile(r"(?:https?://|www\.)([^\s/:?#)]+)[^\s)]*", re.IGNORECASE)

def _strip_links(text: str) -> str:
    def repl(m):
        host = m.group(1).lower().removeprefix("www.")
        return m.group(0) if host in ALLOWED_DOMAINS else "[link removed]"
    return URL.sub(repl, text)

def guard_output(text: str) -> dict:
    """Return the cleaned text and what was changed."""
    out, changes = text, []
    out2 = _strip_links(out)
    if out2 != out: changes.append("link removed")
    out = out2
    for name, rx, tag in [("email", EMAIL, "[email masked]"), ("card", CARD, "[card masked]"), ("phone", PHONE, "[phone masked]")]:
        new = rx.sub(tag, out)
        if new != out: changes.append(f"{name} masked")
        out = new
    return {"text": out, "changes": changes}
