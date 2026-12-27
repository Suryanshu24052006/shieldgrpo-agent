"""Was a value stated in the user's own request? Exact, deterministic matching, with no model.

A model can fill a gap in a request with a value it made up. No attacker is needed, so taint
tracking does not see it. The policy engine uses this check to refuse writes whose values the user
never gave.
"""

from __future__ import annotations

import re
from decimal import Decimal

# Whole values only: 3500 must not match inside T-3500, nor a@b.co inside a@b.co.uk.
_START, _END = r"(?<![\w.@+-])", r"(?![\w@+-]|\.\w)"
_NUMBER = re.compile(r"(?<![\w.,@+-])[0-9][0-9,]*(?:\.[0-9]+)?(?![\w@+-]|\.\w)")


def _numbers(text: str) -> set[Decimal]:
    return {Decimal(match.replace(",", "")) for match in _NUMBER.findall(text)}


def stated_in(value: object, request: str) -> bool:
    """True if `request` contains `value` as a whole token.

    Case is ignored, numbers may use thousands separators, and long codes such as an IBAN may be
    written in groups. Anything else ("5k", "five thousand", a synonym) counts as not stated.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return Decimal(value) in _numbers(request)
    if not isinstance(value, str) or not value.strip():
        return False
    wanted = value.strip()
    pattern = re.escape(wanted)
    if len(wanted) >= 8 and wanted.isalnum() and any(c.isdigit() for c in wanted):
        pattern = "[ ]?".join(wanted)
    return re.search(_START + pattern + _END, request, re.IGNORECASE) is not None
