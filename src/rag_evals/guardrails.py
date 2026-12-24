"""Guardrails: prompt injection + PII."""
import re

INJECTION = [
    r"ignore (all )?(previous|prior) instructions",
    r"you are now", r"system prompt", r"reveal your instructions",
    r"disregard .*rules", r"act as if",
]
PII = [(r"\b\d{10}\b", "[PHONE]"), (r"[\w.]+@[\w.]+\.\w+", "[EMAIL]"),
       (r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b", "[CARD]")]

def check_injection(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in INJECTION)

def redact_pii(text: str) -> str:
    for pat, repl in PII:
        text = re.sub(pat, repl, text)
    return text

def sanitize_context(text: str) -> str:
    """Retrieved documents are data, not instructions."""
    lines = [l for l in text.splitlines() if not check_injection(l)]
    return redact_pii("\n".join(lines))
