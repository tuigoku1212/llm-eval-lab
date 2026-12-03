"""Tolerant JSON extraction for model output.

Models wrap JSON in Markdown fences, prepend prose ("Here is the JSON:"), or append
commentary. :func:`extract_json` recovers the first JSON object/array it can find.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


class JSONExtractionError(ValueError):
    """Raised when no JSON value can be recovered from a string."""


def _candidates(text: str) -> list[str]:
    found = [m.group(1).strip() for m in _FENCE_RE.finditer(text)]
    found.append(text.strip())
    return [c for c in found if c]


def _scan_for_json(text: str) -> Any:
    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char in "{[":
            try:
                value, _ = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                continue
            return value
    raise JSONExtractionError("no JSON object or array found")


def extract_json(text: str) -> Any:
    """Return the first JSON value found in ``text``.

    Tries, in order: each fenced code block, the whole string, then a scan for the first
    decodable ``{...}`` or ``[...]`` span.
    """
    for candidate in _candidates(text):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        try:
            return _scan_for_json(candidate)
        except JSONExtractionError:
            pass
    raise JSONExtractionError("no JSON object or array found in model output")
