#!/usr/bin/env python3
"""Evaluate a Japanese IME against typeret-benchmark public suites."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typeret_benchmark.evaluator import (  # noqa: E402
    DEFAULT_SUITES_DIR,
    compare_predictions,
    evaluate_command,
    evaluate_endpoint,
    evaluate_from_predictions,
    expand_items,
    format_markdown_report,
    load_suite_rows,
    parse_suites,
    summarize_predictions,
    write_json,
    write_jsonl,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--predictions", type=Path, help="Offline predictions JSONL file")
    mode.add_argument("--endpoint", help="HTTP JSON convert endpoint (e.g. http://127.0.0.1:8000/v1/convert)")
    mode.add_argument("--command", help="Local CLI adapter command reading/writing JSON lines")

    parser.add_argument("--suites", default="all", help="Comma-separated suite names or 'all' (default: all)")
    parser.add_argument("--suites-dir", type=Path, default=DEFAULT_SUITES_DIR, help="Directory containing suite JSONL files")
    parser.add_argument("--baseline", type=Path, help="Optional baseline predictions JSONL for paired McNemar comparison")
    parser.add_argument("--out-dir", type=Path, help="Optional output directory for summary.json, report.md, predictions.jsonl, misses.jsonl")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP workers for --endpoint mode")
    parser.add_argument("--api-key", help="Optional Bearer API key for --endpoint mode")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    args = parser.parse_args(argv)

    suites = parse_suites(args.suites)
    rows_by_suite = load_suite_rows(suites, suites_dir=args.suites_dir)

    if args.predictions:
        preds = evaluate_from_predictions(rows_by_suite, args.predictions)
    elif args.endpoint:
        preds = evaluate_endpoint(
            rows_by_suite,
            args.endpoint,
            workers=args.workers,
            api_key=args.api_key,
            timeout=args.timeout,
        )
    else:
        preds = evaluate_command(rows_by_suite, args.command)

    summary = summarize_predictions(preds)
    comparison = None
    if args.baseline:
        base_preds = evaluate_from_predictions(rows_by_suite, args.baseline)
        comparison = compare_predictions(preds, base_preds)
        summary["comparison"] = comparison

    report_md = format_markdown_report(summary, comparison=comparison)
    print(report_md, end="")

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.out_dir / "summary.json", summary)
        (args.out_dir / "report.md").write_text(report_md, encoding="utf-8")
        flat_preds = [row for suite in suites for row in preds[suite]]
        write_jsonl(args.out_dir / "predictions.jsonl", flat_preds)
        misses = [
            it
            for suite in suites
            for it in expand_items({suite: preds[suite]})[suite]
            if not it.get("passed")
        ]
        write_jsonl(args.out_dir / "misses.jsonl", misses)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
