"""typeret-benchmark: zero-token multi-reference Japanese IME benchmark suite."""

from .scoring import (
    canonical_expected,
    detect_format_error,
    exact_mcnemar_p,
    expected_values,
    is_ci_nospace_pass,
    is_pass_prediction,
    is_width_norm_pass,
    levenshtein_distance,
    min_cer,
    normalize_ci_nospace,
    normalize_width,
)
from .phonetic import hiragana_to_katakana, romaji_to_kana_projection

__all__ = [
    "canonical_expected",
    "detect_format_error",
    "exact_mcnemar_p",
    "expected_values",
    "hiragana_to_katakana",
    "is_ci_nospace_pass",
    "is_pass_prediction",
    "is_width_norm_pass",
    "levenshtein_distance",
    "min_cer",
    "normalize_ci_nospace",
    "normalize_width",
    "romaji_to_kana_projection",
]
