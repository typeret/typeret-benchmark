"""Deterministic romaji-to-kana projection with zero oracle leakage.

`romaji_to_kana_projection(raw_input)` depends ONLY on `raw_input` (never on
ground-truth `kana` or `expected`), enabling fair comparison of kana-input IMEs
against raw-romaji IMEs on the same benchmark items.
"""

from __future__ import annotations

import re

_KNOWN_EXT = (
    r"(?:jsonl|yaml|toml|swift|ipynb|proto|xhtml|plist|woff2|cmake|gradle|docker"
    r"|json|yml|tsx|jsx|css|scss|html|xml|sql|csv|tsv|txt|log|env|cfg|ini|conf|lock"
    r"|pdf|png|jpg|jpeg|webp|svg|gif|mp4|mp3|wav|zip|tar|gz|tgz|whl|dmg|app|bin|out"
    r"|py|ts|js|rs|go|md|sh|rb|kt|java|cpp|hpp|cc|hh|db|so|dylib|tsbuildinfo)"
)
_KNOWN_DOTFILES = (
    r"(?:gitignore|gitmodules|gitattributes|prettierrc|eslintrc|editorconfig|npmrc|nvmrc"
    r"|python-version|tool-versions|zshrc|bashrc|zprofile|env(?:\.[A-Za-z0-9_-]+)?|DS_Store)"
)
_PROTECTED_RAW_RE = re.compile(
    r"(?:"
    r"https?://[^\s]+"
    rf"|\.{_KNOWN_DOTFILES}"
    rf"|[A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)*\.{_KNOWN_EXT}"
    r"|[A-Za-z0-9_.-]+/"
    r"|--[A-Za-z][A-Za-z0-9_-]*(?=\s|$)"
    r"|(?<!\S)-[A-Za-z][A-Za-z0-9_-]*(?=\s|$)"
    r"|\bv\d+(?:\.\d+){1,3}(?:-[A-Za-z0-9.]+)?"
    r"|[A-Za-z0-9_]+:[0-9]+"
    r"|[A-Za-z0-9]+_[A-Za-z0-9_]*(?=\s|[.,?!]|$)"
    r"|(?<!\S)[A-Z][A-Za-z0-9-]{1,24}(?=\s)"
    r"|[A-Z]{2,}(?:[0-9]+)?"
    r"|\d+(?:[.,:/-]\d+)*"
    r")"
)
_ACRONYM_PREFIX_RE = re.compile(r"[A-Z]{2,}(?:[0-9]+)?")

_ROMAJI_TABLE: dict[str, str] = {
    "ltsu": "っ", "xtsu": "っ",
    "kya": "きゃ", "kyi": "きぃ", "kyu": "きゅ", "kye": "きぇ", "kyo": "きょ",
    "gya": "ぎゃ", "gyi": "ぎぃ", "gyu": "ぎゅ", "gye": "ぎぇ", "gyo": "ぎょ",
    "sha": "しゃ", "shi": "し",   "shu": "しゅ", "she": "しぇ", "sho": "しょ",
    "sya": "しゃ", "syi": "しぃ", "syu": "しゅ", "sye": "しぇ", "syo": "しょ",
    "zya": "じゃ", "zyi": "じぃ", "zyu": "じゅ", "zye": "じぇ", "zyo": "じょ",
    "jya": "じゃ", "jyi": "じぃ", "jyu": "じゅ", "jye": "じぇ", "jyo": "じょ",
    "cha": "ちゃ", "chi": "ち",   "chu": "ちゅ", "che": "ちぇ", "cho": "ちょ",
    "tya": "ちゃ", "tyi": "ちぃ", "tyu": "ちゅ", "tye": "ちぇ", "tyo": "ちょ",
    "cya": "ちゃ", "cyi": "ちぃ", "cyu": "ちゅ", "cye": "ちぇ", "cyo": "ちょ",
    "dya": "ぢゃ", "dyi": "ぢぃ", "dyu": "でゅ", "dye": "ぢぇ", "dyo": "ぢょ",
    "nya": "にゃ", "nyi": "にぃ", "nyu": "にゅ", "nye": "にぇ", "nyo": "にょ",
    "hya": "ひゃ", "hyi": "ひぃ", "hyu": "ひゅ", "hye": "ひぇ", "hyo": "ひょ",
    "bya": "びゃ", "byi": "びぃ", "byu": "びゅ", "bye": "びぇ", "byo": "びょ",
    "pya": "ぴゃ", "pyi": "ぴぃ", "pyu": "ぴゅ", "pye": "ぴぇ", "pyo": "ぴょ",
    "mya": "みゃ", "myi": "みぃ", "myu": "みゅ", "mye": "みぇ", "myo": "みょ",
    "rya": "りゃ", "ryi": "りぃ", "ryu": "りゅ", "rye": "りぇ", "ryo": "りょ",
    "fya": "ふゃ", "fyu": "ふゅ", "fyo": "ふょ",
    "thi": "てぃ", "tha": "てゃ", "thu": "てゅ", "the": "てぇ", "tho": "てょ",
    "dhi": "でぃ", "dha": "でゃ", "dhu": "でゅ", "dhe": "でぇ", "dho": "でょ",
    "twu": "とぅ", "dwu": "どぅ", "who": "うぉ", "wha": "うぁ", "whi": "うぃ", "whe": "うぇ",
    "tsa": "つぁ", "tsi": "つぃ", "tsu": "つ",   "tse": "つぇ", "tso": "つぉ",
    "kwa": "くぁ", "kwi": "くぃ", "kwu": "くぅ", "kwe": "くぇ", "kwo": "くぉ",
    "gwa": "ぐぁ", "gwi": "ぐぃ", "gwu": "ぐぅ", "gwe": "ぐぇ", "gwo": "ぐぉ",
    "swi": "すぃ", "zwi": "ずぃ",
    "vya": "ゔゃ", "vyu": "ゔゅ", "vyo": "ゔょ",
    "xtu": "っ", "ltu": "っ",
    "xya": "ゃ", "xyu": "ゅ", "xyo": "ょ", "xwa": "ゎ",
    "lya": "ゃ", "lyu": "ゅ", "lyo": "ょ", "lwa": "ゎ",
    "...": "…",
    "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
    "sa": "さ", "si": "し", "su": "す", "se": "せ", "so": "そ",
    "za": "ざ", "zi": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
    "ja": "じゃ", "ji": "じ", "ju": "じゅ", "je": "じぇ", "jo": "じょ",
    "ta": "た", "ti": "ち", "tu": "つ", "te": "て", "to": "と",
    "da": "だ", "di": "ぢ", "du": "づ", "de": "で", "do": "ど",
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "ha": "は", "hi": "ひ", "hu": "ふ", "he": "へ", "ho": "ほ",
    "fa": "ふぁ", "fi": "ふぃ", "fu": "ふ", "fe": "ふぇ", "fo": "ふぉ",
    "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
    "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    "ya": "や", "yu": "ゆ", "yo": "よ",
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    "wa": "わ", "wi": "うぃ", "we": "うぇ", "wo": "を",
    "va": "ゔぁ", "vi": "ゔぃ", "vu": "ゔ", "ve": "ゔぇ", "vo": "ゔぉ",
    "qa": "くぁ", "qi": "くぃ", "qu": "くぅ", "qe": "くぇ", "qo": "くぉ",
    "xa": "ぁ", "xi": "ぃ", "xu": "ぅ", "xe": "ぇ", "xo": "ぉ",
    "la": "ぁ", "li": "ぃ", "lu": "ぅ", "le": "ぇ", "lo": "ぉ",
    "nn": "ん", "n'": "ん",
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お",
    "-": "ー", ",": "、", ".": "。", "[": "「", "]": "」",
    "?": "？", "!": "！", "~": "〜",
}

_SOKUON_CONSONANTS = frozenset("bcdfghjklmpqrstvwxz")
_VOWELS_OR_YN = frozenset("aiueoyn")
_SWALLOWED_JP_HIRA_RUN_RE = re.compile(r"[あいうえおか-もやゆよら-ろわをんっゃゅょ]{7,}")
_SINGLE_TITLE_WORD_RE = re.compile(r"[A-Z][a-z]{1,15}")
_SWALLOWED_PARTICLE_PREFIXES = (
    "kara", "made", "yori", "ya", "wo", "no", "ni", "de", "to", "ha", "ga",
    "he", "te", "ba", "wa",
)
_URL_JAPANESE_PARTICLES = tuple(sorted(_SWALLOWED_PARTICLE_PREFIXES, key=len, reverse=True))
_KNOWN_EXT_SUFFIX_RE = re.compile(r"^(.+?)\.(?:" + _KNOWN_EXT[3:-1] + r")$")


def _convert_romaji_span(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "w":
            j = i
            while j < n and text[j] == "w":
                j += 1
            if j == n or text[j] in " \t.,?!)]":
                out.append(text[i:j])
                i = j
                continue
        if "A" <= ch <= "Z":
            m = _ACRONYM_PREFIX_RE.match(text, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
            out.append(ch)
            i += 1
            continue
        if i + 2 < n and text[i : i + 3] == "tch":
            out.append("っ")
            i += 1
            continue
        if (
            i + 1 < n
            and ch in _SOKUON_CONSONANTS
            and text[i + 1] == ch
            and (
                (i + 2 < n and text[i + 1 : i + 3] in _ROMAJI_TABLE)
                or (i + 3 < n and text[i + 1 : i + 4] in _ROMAJI_TABLE)
            )
        ):
            out.append("っ")
            i += 1
            continue
        matched = False
        for length in (4, 3, 2):
            if i + length <= n:
                cand = text[i : i + length]
                kana = _ROMAJI_TABLE.get(cand)
                if kana is not None:
                    out.append(kana)
                    i += length
                    matched = True
                    break
        if matched:
            continue
        if ch == "n":
            nxt = text[i + 1] if i + 1 < n else ""
            if not nxt or nxt not in _VOWELS_OR_YN:
                out.append("ん")
                i += 1
                continue
        single = _ROMAJI_TABLE.get(ch)
        out.append(single if single is not None else ch)
        i += 1
    return "".join(out)


def _is_pure_kana_conversion(conv: str) -> bool:
    has_kana = False
    for ch in conv:
        if ch.isascii():
            if ch.isalpha():
                return False
            continue
        has_kana = True
    return has_kana


def _is_url_japanese_tail(tail: str) -> bool:
    if len(tail) < 4 or not tail.isalpha() or not tail.islower():
        return False
    for particle in _URL_JAPANESE_PARTICLES:
        if not tail.startswith(particle):
            continue
        rest = tail[len(particle) :]
        if len(rest) < 3:
            continue
        conv = _convert_romaji_span(tail)
        rest_conv = _convert_romaji_span(rest)
        if not _is_pure_kana_conversion(conv) or not _is_pure_kana_conversion(rest_conv):
            continue
        if sum(1 for ch in rest_conv if not ch.isascii()) >= 2:
            return True
    return False


def _split_url_japanese_tail(tok: str) -> str:
    if not tok.startswith(("http://", "https://")):
        return tok
    start = tok.find("://") + 3
    for idx in range(start + 1, len(tok)):
        if not tok[idx].islower():
            continue
        tail = tok[idx:]
        if _is_url_japanese_tail(tail):
            return tok[:idx] + _convert_romaji_span(tail)
    return tok


def _is_swallowed_japanese_span(tok: str) -> bool:
    if len(tok) < 12 or tok.startswith(("http://", "https://")) or _SINGLE_TITLE_WORD_RE.fullmatch(tok):
        return False
    if any(ch in "aeiouyn'" for ch in tok.lower()):
        if _SWALLOWED_JP_HIRA_RUN_RE.search(_convert_romaji_span(tok)) is not None:
            return True
    last_us = tok.rfind("_")
    if last_us >= 0:
        tail = tok[last_us + 1 :]
        if tail:
            for particle in _URL_JAPANESE_PARTICLES:
                if tail.endswith(particle):
                    before = tail[: -len(particle)]
                    if len(before) >= 3 and before.isalpha() and before.islower():
                        return True
            last_non_lower = -1
            for idx, ch in enumerate(tail):
                if not ("a" <= ch <= "z"):
                    last_non_lower = idx
            min_start = last_non_lower + 1
            for particle in _URL_JAPANESE_PARTICLES:
                pos = tail.find(particle, min_start)
                while pos != -1:
                    sub = tail[pos:]
                    rest = sub[len(particle) :]
                    if len(rest) >= 1:
                        conv = _convert_romaji_span(sub)
                        rest_conv = _convert_romaji_span(rest)
                        if (
                            _is_pure_kana_conversion(conv)
                            and _is_pure_kana_conversion(rest_conv)
                            and sum(1 for ch in rest_conv if not ch.isascii()) >= 2
                        ):
                            return True
                    pos = tail.find(particle, pos + 1)
    if "." in tok:
        prefix = tok
        changed = False
        while True:
            m = _KNOWN_EXT_SUFFIX_RE.match(prefix)
            if not m:
                break
            prefix = m.group(1)
            changed = True
        if changed and prefix and prefix.isascii() and prefix.islower() and prefix.isalpha():
            for plen in range(1, min(5, len(prefix))):
                pre = prefix[:plen]
                rest = prefix[plen:]
                if len(rest) < 2 or not rest.isalpha():
                    continue
                if not (pre.startswith("l") or pre.startswith("x") or pre in {"ya", "wo", "no", "ni", "de", "to"}):
                    continue
                if _is_pure_kana_conversion(_convert_romaji_span(pre)):
                    return True
    return False


def romaji_to_kana_projection(raw_input: str) -> str:
    """Deterministically project raw romaji input into mixed Hiragana + protected ASCII."""
    if not raw_input:
        return ""
    out: list[str] = []
    cursor = 0
    for m in _PROTECTED_RAW_RE.finditer(raw_input):
        if m.start() > cursor:
            out.append(_convert_romaji_span(raw_input[cursor : m.start()]))
        tok = m.group(0)
        if _is_swallowed_japanese_span(tok):
            out.append(_convert_romaji_span(tok))
        elif tok.startswith(("http://", "https://")):
            out.append(_split_url_japanese_tail(tok))
        else:
            out.append(tok)
        cursor = m.end()
    if cursor < len(raw_input):
        out.append(_convert_romaji_span(raw_input[cursor:]))
    return "".join(out)


def hiragana_to_katakana(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            out.append(chr(code + 0x60))
        else:
            out.append(ch)
    return "".join(out)
