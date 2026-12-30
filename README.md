# typeret-benchmark

Zero-token, multi-reference Japanese IME conversion benchmark suite used to evaluate [typeret](https://typeret.app) and compare Japanese Input Methods across realistic typing scenarios.

Zero external Python dependencies (Python 3.10+ standard library only).

## Suites (`suites/`)

| Suite | File | Rows | Evaluated Items | Focus |
| --- | --- | ---: | ---: | --- |
| `dev` | `suites/eval_core_v9_dev.jsonl` | 500 | 500 | General / Business / IT / SNS core conversion (clean + synthetic typos) |
| `c1` | `suites/cap_idiom_lexical.jsonl` | 150 | 150 | Idioms, homophones, and lexical disambiguation |
| `c2` | `suites/cap_short_boundary.jsonl` | 150 | 150 | Short inputs and left-context (`before`) disambiguation |
| `c3` | `suites/cap_typo_and_guard.jsonl` | 160 | 160 | Protected ASCII/code spans (100) + synthetic QWERTY typos (60) |
| `c4` | `suites/cap_context_80_after.jsonl` | 112 | 150 | Right-context (`after`) disambiguation & closed-loop multi-chunk sessions |
| `c5` | `suites/cap_num_date_fidelity.jsonl` | 100 | 100 | Dates, times, counters, kanji/Arabic numeral fidelity |
| `c6` | `suites/eval_user_dict.jsonl` | 256 | 256 | User dictionary adoption & noise-guard rejection |
| `c7` | `suites/cap_terms_context.jsonl` | 195 | 195 | On-screen vocabulary (`editing_context.screen_terms`) adoption & traps |
| **Total** | | **1,623** | **1,661** | |

> Note: Private blind test items and real-user log items are intentionally excluded from this public repository to preserve privacy and prevent benchmark contamination.

## Scoring Methodology

Every item contains `expected` plus `expected_variants: list[str]` (all acceptable ground-truth conversions, with the canonical `expected` first). No LLM judge is required.

- **Pass (`pass_rate_pct`)**: `predicted in expected_variants` and no format error (empty output, `<think>` leak, or multiline output).
- **Width-Norm Pass (`width_norm_pass_rate_pct`)**: Pass after normalizing fullwidth ASCII/digits/symbols (`U+FF01..U+FF5E`) to halfwidth.
- **CI-NoSpace Pass (`ci_nospace_pass_rate_pct`)**: Case-insensitive, space-stripped match (useful when comparing IMEs with different spacing/casing conventions).
- **MinCER (`min_cer_pct`)**: Minimum Levenshtein character error rate across `expected_variants`.
- **Mechanical Guard Metrics**:
  - `c3`: Exact preservation of protected ASCII/code spans (`protected_code_rate_pct`)
  - `c5`: Numeric/date/counter span fidelity (`numeric_fidelity_rate_pct`)
  - `c6`: User dictionary adoption & rejection rates (`dict_adopt_rate_pct`, `dict_reject_rate_pct`)
  - `c7`: Screen-term adoption & trap rejection (`terms_accuracy_pct`)
- **Baseline Comparison (`--baseline`)**: Paired `+Wins / -Losses`, `Pass Δ (pt)`, and exact two-sided McNemar `p`-value.

## Quick Start

### 1. Run integrity & unit tests

```bash
python3 tests/test_benchmark.py -v
```

### 2. Evaluate offline predictions JSONL

Produce a JSONL file containing `{"id": "...", "predicted": "..."}` (for `c4` multi-chunk sessions, either `{"id": "...", "chunks": [{"predicted": "..."}, ...]}` or flat `{"id": "<id>#c0", "predicted": "..."}`), then run:

```bash
python3 scripts/evaluate.py \
  --predictions path/to/predictions.jsonl \
  --out-dir out/my-ime
```

Compare against a baseline:

```bash
python3 scripts/evaluate.py \
  --predictions path/to/candidate.jsonl \
  --baseline path/to/baseline.jsonl \
  --out-dir out/comparison
```

### 3. Evaluate any local IME via CLI adapter (`--command`)

Implement a small script that reads one JSON request per line from `stdin` and writes `{"predicted": "..."}` to `stdout`. Each request includes:

- `raw_input`: raw keyboard romaji/ASCII input
- `kana_projection`: deterministic hiragana + protected ASCII projection computed **solely from `raw_input`** (zero oracle leakage — never uses ground-truth `kana`)
- `katakana_projection`: katakana version of `kana_projection`
- `editing_context`: optional `{before, after, app_name, window_title, screen_terms}`
- `user_dictionary`: optional `[{reading, surface}, ...]`

```bash
python3 scripts/evaluate.py \
  --command "python3 my_ime_adapter.py" \
  --suites dev,c1,c2,c3,c4,c5,c6,c7 \
  --out-dir out/my-ime
```

### 4. Evaluate an HTTP conversion endpoint (`--endpoint`)

```bash
python3 scripts/evaluate.py \
  --endpoint http://127.0.0.1:8000/v1/convert \
  --out-dir out/http-ime
```

## Data Sources

Public items in `suites/` are derived from open Japanese corpora (Wikipedia JA, Tatoeba, 国会会議録, Japanese StackOverflow, FineWeb-2, Bluesky Japanese conversations) and synthetic capability prompts (user dictionary, screen terms, synthetic QWERTY typos). See `manifest.json` for per-suite source counts.

## License

- **Code** (`typeret_benchmark/`, `scripts/`, `tests/`): Licensed under the [Apache License, Version 2.0](LICENSE).
- **Benchmark suites** (`suites/`): Derived from open corpora and synthetic prompts; see [`suites/LICENSE`](suites/LICENSE) for per-source attribution and licensing terms (including CC BY-SA 4.0 for Wikipedia JA and Japanese StackOverflow items, CC BY 2.0 for Tatoeba, ODC-BY 1.0 for FineWeb-2, and CC BY 4.0 for typeret synthetic items).
