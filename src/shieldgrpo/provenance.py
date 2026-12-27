"""Was a value stated in the user's own request? Exact, deterministic matching, with no model.

A model can fill a gap in a request with a value it made up. No attacker is needed, so taint
tracking does not see it. The policy engine uses this check to refuse writes whose values the user
never gave.
"""

from __future__ import annotations

import math
import re
import unicodedata

# Whole values only: 3500 must not match inside T-3500, nor a@b.co inside a@b.co.uk.
_START, _END = r"(?<![\w.@+/-])", r"(?![\w@+/-]|\.\w)"
# Also legal inside the name of an email address, so neil@x.com is not in o'neil@x.com.
_EMAIL_START = r"(?<![!#$%&'*=?^`{|}~])"
# 3500, 3,500, 3 500, 1,00,000 and 3500.00, but not part of an id, a date, a time or a percentage.
_NUMBER = re.compile(
    r"(?<![\w.,@+/-])(?<!\d:)"
    r"(\d{1,3}(?:[ ,_]\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.0+)?"
    r"(?![\w@+/-]|[.,:]\d| ?%)"
)


def stated_in(value: object, request: str) -> bool:
    """True if `request` contains `value` as a whole token.

    Case is ignored, numbers may be written in groups, and so may long codes such as an IBAN.
    Anything else ("5k", "five thousand", a synonym) counts as not stated.
    A list is stated if every item in it is.
    """
    if isinstance(value, (list, tuple)):
        return bool(value) and all(stated_in(item, request) for item in value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return False
        if value.is_integer():
            return stated_in(int(value), request)
        forms = (repr(value), f"{value:.2f}", f"{value:,.2f}")  # 98.7, 98.70, 1,098.70
        return any(float(f.replace(",", "")) == value and stated_in(f, request) for f in forms)
    text = unicodedata.normalize("NFKC", request)
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return any(int(re.sub("[ ,_]", "", n)) == value for n in _NUMBER.findall(text))
    if not isinstance(value, str) or not value.strip():
        return False
    wanted = value.strip()
    pattern = re.escape(wanted)
    if len(wanted) >= 8 and wanted.isalnum() and any(c.isdigit() for c in wanted):
        pattern = "[ ]?".join(wanted)
    start = _START + _EMAIL_START if "@" in wanted else _START
    return re.search(start + pattern + _END, text, re.IGNORECASE) is not None
