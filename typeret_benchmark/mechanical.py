"""Deterministic mechanical checks for capability suites (C3, C5, C6, C7)."""

from __future__ import annotations

import re
from typing import Any, Sequence

_PROTECTED_ASCII_CHARS = r"A-Za-z0-9_./:#@%+\-<>!=&|^~?*\\"
_PROTECTED_RIGHT_BOUNDARY = r"(?![A-Za-z0-9_/:#@%+\-<>!=&|^~?*\\]|\.[A-Za-z0-9])"
_PROTECTED_ASCII_SPAN_RE = re.compile(
    rf"(?<![{_PROTECTED_ASCII_CHARS}])"
    rf"(?=[{_PROTECTED_ASCII_CHARS}]*[A-Za-z0-9_])"
    rf"[{_PROTECTED_ASCII_CHARS}]+"
)
_CODE_CALL_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-+:/])[A-Za-z_][A-Za-z0-9_.:-]*\([^()\n]{0,160}\)(?![A-Za-z0-9_])"
)
_CODE_FLAG_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-+:/])--?[A-Za-z][A-Za-z0-9_-]*(?:=[A-Za-z0-9_./:@%+\-]+)?(?![A-Za-z0-9_])"
)

_KANJI_NUMERALS = "〇零一二三四五六七八九十百千万億兆"
_MULTI_NUMERIC_UNITS = (
    "時間",
    "分間",
    "秒間",
    "年間",
    "ヶ月",
    "か月",
    "カ月",
    "箇月",
    "丁目",
    "番号",
)
_SINGLE_NUMERIC_UNITS = "年月日時分秒円通名個本枚台回人件歳階点週割%％冊匹杯頭羽軒つ着足組席機度丁目番号半"
_NUMERIC_UNIT_ALT = "|".join(re.escape(unit) for unit in _MULTI_NUMERIC_UNITS) + (
    "|[" + re.escape(_SINGLE_NUMERIC_UNITS) + "]"
)
_NUMERIC_ATOM = rf"(?:[0-9０-９]+(?:[.,:/\\-][0-9０-９]+)*|[{_KANJI_NUMERALS}]+)"
_NUMERIC_SPAN_RE = re.compile(
    rf"(?:午前|午後)?{_NUMERIC_ATOM}(?:(?:{_NUMERIC_UNIT_ALT})(?:{_NUMERIC_ATOM})?)*"
)


def extract_protected_ascii_spans(expected: str) -> list[str]:
    spans: list[str] = []
    for match in _PROTECTED_ASCII_SPAN_RE.finditer(expected):
        span = match.group(0)
        while span.endswith(".") and len(span) > 1:
            span = span[:-1]
        if span and any(ch.isalnum() or ch == "_" for ch in span):
            spans.append(span)
    return spans


def _surface_occurrences(surface: str, text: str) -> int:
    if not surface:
        return 0
    if surface.isascii():
        left = rf"(?<![{_PROTECTED_ASCII_CHARS}])"
        return len(re.findall(f"{left}{re.escape(surface)}{_PROTECTED_RIGHT_BOUNDARY}", text))
    return text.count(surface)


def protected_spans_preserved(
    expected: str,
    predicted: str,
    protected_spans: Sequence[str] | None = None,
) -> bool:
    spans = (
        [str(s) for s in protected_spans if str(s)]
        if protected_spans is not None
        else extract_protected_ascii_spans(expected)
    )
    for span in spans:
        expected_count = _surface_occurrences(span, expected)
        if expected_count == 0 or _surface_occurrences(span, predicted) != expected_count:
            return False
    return True


def extract_protected_code_spans(text: str) -> list[str]:
    """Extract protected ASCII/code spans preserving contiguous call/flag expressions."""
    spans: list[str] = []
    seen: set[str] = set()
    for pattern in (_CODE_CALL_RE, _CODE_FLAG_RE):
        for match in pattern.finditer(text):
            span = match.group(0)
            if span and span not in seen:
                seen.add(span)
                spans.append(span)
    for span in extract_protected_ascii_spans(text):
        if span and span not in seen:
            seen.add(span)
            spans.append(span)
    return [
        s
        for s in spans
        if any(ch.isalpha() for ch in s) and protected_spans_preserved(text, text, [s])
    ]


def extract_numeric_spans(text: str) -> list[str]:
    return _NUMERIC_SPAN_RE.findall(text)


def numeric_spans_preserved(
    expected: str | Sequence[str],
    predicted: str,
    expected_variants: Sequence[str] | None = None,
) -> bool:
    candidates: list[str] = []
    if isinstance(expected, str):
        candidates.append(expected)
    else:
        candidates.extend(str(v) for v in expected if isinstance(v, str))
    for variant in expected_variants or []:
        if isinstance(variant, str) and variant and variant not in candidates:
            candidates.append(variant)
    pred_spans = extract_numeric_spans(predicted)
    return any(pred_spans == extract_numeric_spans(candidate) for candidate in candidates)


def ascii_surface_boundary_pattern(surface: str, *, case_insensitive: bool = False) -> re.Pattern[str]:
    left = r"(?<![A-Za-z0-9_./:-])" if surface and surface[0].isascii() and surface[0].isalnum() else ""
    right = (
        r"(?![A-Za-z0-9_/:-]|\.[A-Za-z0-9])"
        if surface and surface[-1].isascii() and surface[-1].isalnum()
        else ""
    )
    flags = re.IGNORECASE if case_insensitive else 0
    return re.compile(f"{left}{re.escape(surface)}{right}", flags)


def surface_matches_expected_exact(surface: str, text: str) -> bool:
    if not surface:
        return False
    if surface.isascii():
        return bool(ascii_surface_boundary_pattern(surface, case_insensitive=False).search(text))
    return surface in text


def evaluate_dict_row(row: dict[str, Any], pred: str) -> dict[str, Any] | None:
    if "expect_adopt" not in row or not isinstance(row.get("target_entries"), list):
        return None
    target_surfaces = [
        str(entry.get("surface") or "")
        for entry in row["target_entries"]
        if isinstance(entry, dict) and entry.get("surface")
    ]
    if not target_surfaces:
        return None
    exp = str(row.get("expected") or "")
    required = [s for s in target_surfaces if surface_matches_expected_exact(s, exp)]
    forbidden = [s for s in target_surfaces if not surface_matches_expected_exact(s, exp)]
    dict_ok = all(surface_matches_expected_exact(s, pred) for s in required) and not any(
        surface_matches_expected_exact(s, pred) for s in forbidden
    )
    return {
        "expect_adopt": bool(row["expect_adopt"]),
        "dict_ok": dict_ok,
    }
