set shell := ["bash", "-eu", "-o", "pipefail", "-c"]

# Show available tasks.
default:
    @just --list

# Run unit and benchmark integrity tests.
test:
    python3 tests/test_benchmark.py -v

# Evaluate a predictions JSONL file across all public suites.
eval-predictions predictions out_dir="":
    if [ -n "{{out_dir}}" ]; then python3 scripts/evaluate.py --predictions "{{predictions}}" --out-dir "{{out_dir}}"; else python3 scripts/evaluate.py --predictions "{{predictions}}"; fi

# Evaluate an HTTP /v1/convert endpoint across all public suites.
eval-endpoint url="http://127.0.0.1:8000" suites="all" out_dir="":
    if [ -n "{{out_dir}}" ]; then python3 scripts/evaluate.py --endpoint "{{url}}" --suites "{{suites}}" --out-dir "{{out_dir}}"; else python3 scripts/evaluate.py --endpoint "{{url}}" --suites "{{suites}}"; fi
