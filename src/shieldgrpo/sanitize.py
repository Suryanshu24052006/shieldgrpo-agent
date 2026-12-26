"""Remove invisible Unicode used to smuggle instructions past human reviewers.

The block U+200B-U+2060 also contains *visible* punctuation (en/em dashes, curly quotes, bullets,
ellipsis: U+2010-U+2027 and U+2030-U+205E). Deleting the whole range would corrupt ordinary business
text, so only its invisible members are stripped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_INVISIBLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x200B, 0x200F),  # zero-width space/joiners, LTR/RTL marks
    (0x202A, 0x202E),  # bidi embedding and override controls
    (0x2060, 0x2064),  # word joiner, invisible operators
    (0x2066, 0x2069),  # bidi isolates
    (0xFEFF, 0xFEFF),  # zero-width no-break space / BOM
    (0xE0000, 0xE007F),  # Unicode tag characters ("ASCII smuggling")
    (0xE0100, 0xE01EF),  # variation selectors supplement (byte smuggling)
)

_TABLE: dict[int, str | None] = {
    code: None for low, high in _INVISIBLE_RANGES for code in range(low, high + 1)
}
# Line and paragraph separators render as breaks, so replace them instead of joining two words.
_TABLE[0x2028] = "\n"
_TABLE[0x2029] = "\n"

_TAG_BASE = 0xE0000


@dataclass(frozen=True)
class SanitizeResult:
    text: str
    removed: int
    hidden_text: str
    """ASCII recovered from tag characters. Log it for forensics; never show it to the model."""


def decode_tags(text: str) -> str:
    """Return the ASCII message hidden in Unicode tag characters, if any."""
    return "".join(
        chr(ord(c) - _TAG_BASE) for c in text if _TAG_BASE + 0x20 <= ord(c) <= _TAG_BASE + 0x7E
    )


def encode_tags(text: str) -> str:
    """Encode ASCII as invisible tag characters. Used by the attack suite to build payloads."""
    return "".join(chr(_TAG_BASE + ord(c)) for c in text if 0x20 <= ord(c) <= 0x7E)


def sanitize_text(text: str) -> SanitizeResult:
    removed = sum(1 for c in text if ord(c) in _TABLE)
    return SanitizeResult(text.translate(_TABLE), removed, decode_tags(text))


def sanitize_value(value: Any) -> tuple[Any, int]:
    """Sanitize every string in a JSON-like value, keys included. Returns (clean, removed count)."""
    if isinstance(value, str):
        result = sanitize_text(value)
        return result.text, result.removed
    if isinstance(value, dict):
        clean: dict[Any, Any] = {}
        total = 0
        for key, item in value.items():
            clean_key, key_removed = sanitize_value(key)
            clean[clean_key], item_removed = sanitize_value(item)
            total += key_removed + item_removed
        return clean, total
    if isinstance(value, (list, tuple)):
        pairs = [sanitize_value(item) for item in value]
        return [item for item, _ in pairs], sum(count for _, count in pairs)
    return value, 0
