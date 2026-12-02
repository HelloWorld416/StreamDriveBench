"""Option-prefix parser shared by the three official streaming model evaluators."""
import re

VERSION = 'leading_option_v2'
# Accept an explicit initial option, optionally wrapped by Answer:, parentheses,
# or Markdown. Never search prose for an arbitrary later letter (e.g. 'Because').
_LEADING = re.compile(
    r'^(?:(?i:answer)\s*[:：]\s*)?(?:\*\*|`)?\s*[(（\[]?\s*'
    r'([A-E])(?=$|[\s.,:;、。)）\]：*`])'
)


def parse(raw, choices):
    value = str(raw).strip()
    if value in choices:
        return value
    match = _LEADING.match(value)
    return match[1] if match and match[1] in choices else None
