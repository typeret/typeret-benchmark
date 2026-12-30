"""Deterministic, zero-token multi-reference scoring primitives for Japanese IME evaluation.

Every benchmark item provides `expected` plus `expected_variants: list[str]` (all
acceptable ground-truth conversions, with `expected` first):
  - Primary metric: `pass` (`predicted in expected_variants` and no format error).
  - Companion metrics: `width_norm_pass` (fullwidth/halfwidth ASCII normalized match),
    `ci_nospace_pass` (case-insensitive space-stripped match), `min_cer` (minimum
    Levenshtein character error rate across `expected_variants`), and `format_error`.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

_WIDTH_TABLE = str.maketrans(
    "".join(chr(c) for c in range(0xFF01, 0xFF5F)),
    "".join(chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)),
)

_CI_NOSPACE_SPACE_RE = re.compile(r"[ \u3000]")


def canonical_expected(expected: Any) -> tuple[str, list[str]]:
    if isinstance(expected, str):
        return expected, [expected] if expected else []
    if isinstance(expected, Sequence) and not isinstance(expected, (bytes, bytearray)):
        items = [str(x) for x in expected if isinstance(x, str) and x]
        primary = items[0] if items else ""
        return primary, items
    text = str(expected or "")
    return text, [text] if text else []


def expected_values(expected: Any, expected_variants: Any = None) -> list[str]:
    """Return deduplicated list of all acceptable conversions, with primary `expected` first."""
    primary, primary_list = canonical_expected(expected)
    out: list[str] = []
    if primary:
        out.append(primary)
    for item in primary_list[1:]:
        if item and item not in out:
            out.append(item)
    if isinstance(expected_variants, Sequence) and not isinstance(
        expected_variants, (str, bytes, bytearray)
    ):
        for item in expected_variants:
            if isinstance(item, str) and item and item not in out:
                out.append(item)
    return out if out else [""]


def detect_format_error(predicted: str | None) -> str | None:
    if predicted is None or not str(predicted).strip():
        return "empty_output"
    text = str(predicted)
    if "<think>" in text or "<|channel>thought" in text:
        return "think_leak"
    if "\n" in text.strip():
        return "multiline"
    return None


def normalize_width(text: str) -> str:
    return str(text).translate(_WIDTH_TABLE)


def normalize_ci_nospace(text: str) -> str:
    """Casefold and strip ASCII/fullwidth spaces for spec-difference-aware matching."""
    return _CI_NOSPACE_SPACE_RE.sub("", str(text)).casefold()


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def min_cer(references: Sequence[str], hypothesis: str) -> float:
    valid_refs = [r for r in references if r]
    if not valid_refs:
        return 0.0 if not hypothesis else 1.0
    return min(levenshtein_distance(ref, hypothesis) / len(ref) for ref in valid_refs)


def is_pass_prediction(
    expected: Any,
    predicted: str,
    expected_variants: Any = None,
) -> bool:
    """Return True iff `predicted` has no format error and matches any acceptable variant."""
    if detect_format_error(predicted) is not None:
        return False
    return predicted in expected_values(expected, expected_variants)


def is_width_norm_pass(
    expected: Any,
    predicted: str,
    expected_variants: Any = None,
) -> bool:
    if detect_format_error(predicted) is not None:
        return False
    variants = expected_values(expected, expected_variants)
    return normalize_width(predicted) in {normalize_width(v) for v in variants}


def is_ci_nospace_pass(
    expected: Any,
    predicted: str,
    expected_variants: Any = None,
) -> bool:
    if detect_format_error(predicted) is not None:
        return False
    variants = expected_values(expected, expected_variants)
    return normalize_ci_nospace(predicted) in {normalize_ci_nospace(v) for v in variants}


def exact_mcnemar_p(wins: int, losses: int) -> float:
    total = wins + losses
    if total == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(total, i) for i in range(k + 1)) / (2**total)
    return round(min(1.0, 2.0 * tail), 4)
