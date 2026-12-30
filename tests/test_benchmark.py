#!/usr/bin/env python3
"""Offline unit and integrity tests for typeret-benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typeret_benchmark.evaluator import (  # noqa: E402
    DEFAULT_SUITES,
    PUBLIC_SUITE_FILES,
    compare_predictions,
    evaluate_command,
    evaluate_from_predictions,
    load_suite_rows,
    summarize_predictions,
)
from typeret_benchmark.mechanical import (  # noqa: E402
    extract_protected_code_spans,
    numeric_spans_preserved,
    protected_spans_preserved,
)
from typeret_benchmark.phonetic import hiragana_to_katakana, romaji_to_kana_projection  # noqa: E402
from typeret_benchmark.scoring import (  # noqa: E402
    detect_format_error,
    exact_mcnemar_p,
    is_pass_prediction,
    is_width_norm_pass,
    min_cer,
)


class SuiteIntegrityTests(unittest.TestCase):
    def test_all_public_suites_exist_and_match_manifest(self) -> None:
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        rows_by_suite = load_suite_rows(DEFAULT_SUITES)
        seen_ids: set[str] = set()
        for suite in DEFAULT_SUITES:
            rows = rows_by_suite[suite]
            self.assertGreater(len(rows), 0, suite)
            self.assertEqual(len(rows), manifest["suites"][suite]["count"], suite)
            for row in rows:
                rid = str(row.get("id") or "")
                self.assertTrue(rid, f"missing id in {suite}")
                self.assertNotIn(rid, seen_ids, f"duplicate id {rid}")
                seen_ids.add(rid)
                self.assertTrue(str(row.get("raw_input") or ""), f"empty raw_input in {rid}")
                self.assertTrue(str(row.get("expected") or ""), f"empty expected in {rid}")
                # Privacy guard: zero real user logs in public benchmark suites.
                self.assertNotEqual(row.get("source"), "real_user_logs", rid)
                self.assertNotEqual(row.get("bucket"), "real_user_logs", rid)
                self.assertNotEqual(row.get("domain"), "real_user", rid)
                self.assertNotEqual(row.get("tag"), "real_typo", rid)

    def test_no_private_suite_files_present(self) -> None:
        suite_names = {p.name for p in (ROOT / "suites").glob("*.jsonl")}
        self.assertEqual(suite_names, set(PUBLIC_SUITE_FILES.values()))
        self.assertNotIn("eval_core_v9_blind.jsonl", suite_names)
        self.assertNotIn("eval_canary_real_user.jsonl", suite_names)
        self.assertNotIn("eval_splitter_midword_repro.jsonl", suite_names)


class ScoringAndMechanicalTests(unittest.TestCase):
    def test_multi_reference_and_width_norm(self) -> None:
        self.assertTrue(is_pass_prediction("行く", "いく", ["行く", "いく"]))
        self.assertFalse(is_pass_prediction("行く", "逝く", ["行く", "いく"]))
        self.assertTrue(is_width_norm_pass("300円", "３００円"))
        self.assertEqual(detect_format_error(""), "empty_output")
        self.assertEqual(detect_format_error("<think>x</think>あ"), "think_leak")
        self.assertEqual(detect_format_error("a\nb"), "multiline")
        self.assertEqual(min_cer(["テスト", "てすと"], "テスト"), 0.0)
        self.assertLess(exact_mcnemar_p(12, 1), 0.01)

    def test_protected_code_and_numeric(self) -> None:
        txt = "find_max(data,begin,end)を呼び出して --flag=val を使う"
        spans = extract_protected_code_spans(txt)
        self.assertTrue(protected_spans_preserved(txt, txt, spans))
        self.assertFalse(
            protected_spans_preserved(txt, "find_max(begin,data,end)を呼び出して --flag=val を使う", spans)
        )
        self.assertTrue(numeric_spans_preserved("午前9時30分に集合", "午前9時30分に集合"))
        self.assertFalse(numeric_spans_preserved("午前9時30分に集合", "午後9時30分に集合"))

    def test_zero_oracle_romaji_projection(self) -> None:
        hira = romaji_to_kana_projection("APIwotsukattekyouno2026nenwoshiraberu")
        self.assertIn("API", hira)
        self.assertIn("2026", hira)
        self.assertIn("きょう", hira)
        self.assertEqual(hiragana_to_katakana("にほんご"), "ニホンゴ")


class EvaluatorEndToEndTests(unittest.TestCase):
    def test_offline_predictions_and_baseline_comparison(self) -> None:
        rows_by_suite = {
            "dev": load_suite_rows(["dev"])["dev"][:5],
            "c4": [r for r in load_suite_rows(["c4"])["c4"] if r.get("chunks")][:2],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cand_path = root / "cand.jsonl"
            base_path = root / "base.jsonl"
            cand_rows = []
            base_rows = []
            for r in rows_by_suite["dev"]:
                cand_rows.append({"id": r["id"], "predicted": r["expected"]})
                base_rows.append({"id": r["id"], "predicted": "誤変換"})
            for r in rows_by_suite["c4"]:
                cand_rows.append(
                    {"id": r["id"], "chunks": [{"predicted": ch["expected"]} for ch in r["chunks"]]}
                )
                base_rows.append(
                    {"id": r["id"], "chunks": [{"predicted": "誤変換"} for _ in r["chunks"]]}
                )
            cand_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in cand_rows) + "\n", encoding="utf-8")
            base_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in base_rows) + "\n", encoding="utf-8")

            cand = evaluate_from_predictions(rows_by_suite, cand_path)
            base = evaluate_from_predictions(rows_by_suite, base_path)
            summary = summarize_predictions(cand)
            self.assertEqual(summary["overall"]["pass_rate_pct"], 100.0)
            comp = compare_predictions(cand, base)
            self.assertEqual(comp["overall"]["losses"], 0)
            self.assertGreater(comp["overall"]["wins"], 5)

    def test_command_adapter_closed_loop_c4(self) -> None:
        rows_by_suite = {
            "c4": [r for r in load_suite_rows(["c4"])["c4"] if r.get("chunks")][:1],
        }
        adapter_code = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    print(json.dumps({'predicted': req['kana_projection']}, ensure_ascii=False), flush=True)\n"
        )
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "adapter.py"
            script.write_text(adapter_code, encoding="utf-8")
            res = evaluate_command(rows_by_suite, f"{sys.executable} {script}")
            session = res["c4"][0]
            self.assertEqual(len(session["chunks"]), len(rows_by_suite["c4"][0]["chunks"]))
            if len(session["chunks"]) >= 2:
                # Closed-loop check: second chunk's before context includes first chunk's prediction.
                first_pred = session["chunks"][0]["predicted"]
                second_before = session["chunks"][1]["editing_context"]["before"]
                self.assertIn(first_pred[-10:], second_before)

    def test_cli_help_and_run(self) -> None:
        rows = load_suite_rows(["c5"])["c5"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            preds_path = root / "c5_perfect.jsonl"
            out_dir = root / "out"
            preds_path.write_text(
                "\n".join(json.dumps({"id": r["id"], "predicted": r["expected"]}, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/evaluate.py"),
                    "--suites",
                    "c5",
                    "--predictions",
                    str(preds_path),
                    "--out-dir",
                    str(out_dir),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("100.00", proc.stdout)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["suites"]["c5"]["pass_rate_pct"], 100.0)
            self.assertEqual(summary["suites"]["c5"]["mechanical"]["numeric_fidelity_rate_pct"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
