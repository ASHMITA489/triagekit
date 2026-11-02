"""Mask PII before any model call. Only masked text is ever stored.

Covered: email addresses, payment-card numbers (13-19 digits passing the Luhn check), and
phone numbers that are either ``+``-prefixed or written with separators.
Known gaps, by design to avoid masking order/ticket ids: unseparated local phone numbers
(e.g. ``9876543210``) and long digit runs that fail the Luhn check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMAIL_TOKEN = "[EMAIL]"
CARD_TOKEN = "[CARD]"
PHONE_TOKEN = "[PHONE]"

_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)
_CARD = re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")
_PHONE = re.compile(
    r"(?<![\w.+-])"
    r"(?:\+\d[\d ().-]{5,22}\d"  # international, +-prefixed
    r"|\(?\d{2,5}\)?[ .-]\d{2,5}(?:[ .-]\d{2,5}){0,3})"  # separated local
    r"(?![\w-]|\.\d)"
)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$|^\d{2}-\d{2}-\d{4}$")
_IPV4 = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


@dataclass
class MaskResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def mask_pii(text: str) -> MaskResult:
    counts = {"email": 0, "card": 0, "phone": 0}

    def email(m: re.Match[str]) -> str:
        counts["email"] += 1
        return EMAIL_TOKEN

    def card(m: re.Match[str]) -> str:
        if not luhn_ok(_digits(m.group())):
            return m.group()
        counts["card"] += 1
        return CARD_TOKEN

    def phone(m: re.Match[str]) -> str:
        s = m.group()
        n = len(_digits(s))
        if not 7 <= n <= 15 or _ISO_DATE.match(s) or _IPV4.match(s):
            return s
        counts["phone"] += 1
        return PHONE_TOKEN

    # Order matters: cards before phones, since spaced card numbers also look like phones.
    text = _EMAIL.sub(email, text)
    text = _CARD.sub(card, text)
    text = _PHONE.sub(phone, text)
    return MaskResult(text=text, counts={k: v for k, v in counts.items() if v})
