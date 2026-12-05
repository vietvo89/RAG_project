"""Input guardrails and PII redaction.

These are cheap first-line defenses. Prompt-injection heuristics are easy to bypass, so the
graph also delimits retrieved text as data and the generation prompt forbids following it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all |any |the )?(previous|prior|above) (instructions|prompts?)",
        r"disregard (all |the )?(previous|prior|above) (instructions|prompts?)",
        r"(reveal|print|show|repeat) (me )?(your|the) (system|hidden) prompt",
        r"you are now (in )?(developer|dan|jailbreak) mode",
    )
]
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    reason: str = ""


def check_input(text: str, max_chars: int) -> GuardVerdict:
    if not text.strip():
        return GuardVerdict(False, "empty")
    if len(text) > max_chars:
        return GuardVerdict(False, "too_long")
    if any(p.search(text) for p in _INJECTION_PATTERNS):
        return GuardVerdict(False, "prompt_injection")
    return GuardVerdict(True)


def redact_pii(text: str) -> str:
    """Mask emails and phone-like numbers, e.g. before text reaches logs or traces."""
    return _PHONE.sub("[PHONE]", _EMAIL.sub("[EMAIL]", text))
