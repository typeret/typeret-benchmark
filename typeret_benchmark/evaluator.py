"""Standalone evaluator for typeret-benchmark public suites.

Supports three evaluation modes with zero third-party dependencies:
  1. Offline predictions JSONL (`--predictions path/to/preds.jsonl`)
  2. Live HTTP JSON endpoint (`--endpoint http://127.0.0.1:8000/v1/convert`)
  3. Custom CLI adapter over JSON lines stdin/stdout (`--command "python3 adapter.py"`)
"""

from __future__ import annotations

import collections
import http.client
import json
import shlex
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

from .mechanical import (
    evaluate_dict_row,
    extract_protected_code_spans,
    numeric_spans_preserved,
    protected_spans_preserved,
    surface_matches_expected_exact,
)
from .phonetic import hiragana_to_katakana, romaji_to_kana_projection
from .scoring import (
    canonical_expected,
    detect_format_error,
    exact_mcnemar_p,
    expected_values,
    is_ci_nospace_pass,
    is_pass_prediction,
    is_width_norm_pass,
    min_cer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUITES_DIR = REPO_ROOT / "suites"
DEFAULT_SUITES = ("dev", "c1", "c2", "c3", "c4", "c5", "c6", "c7")

PUBLIC_SUITE_FILES: dict[str, str] = {
    "dev": "eval_core_v9_dev.jsonl",
    "c1": "cap_idiom_lexical.jsonl",
    "c2": "cap_short_boundary.jsonl",
    "c3": "cap_typo_and_guard.jsonl",
    "c4": "cap_context_80_after.jsonl",
    "c5": "cap_num_date_fidelity.jsonl",
    "c6": "eval_user_dict.jsonl",
    "c7": "cap_terms_context.jsonl",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_suites(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(DEFAULT_SUITES)
    suites = [s.strip().lower() for s in raw.split(",") if s.strip()]
    if not suites:
        raise ValueError("No suites selected")
    for s in suites:
        if s not in PUBLIC_SUITE_FILES:
            raise ValueError(f"Unknown suite {s!r}; valid={sorted(PUBLIC_SUITE_FILES)}")
    return suites


def load_suite_rows(
    suites: Sequence[str],
    *,
    suites_dir: Path = DEFAULT_SUITES_DIR,
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for suite in suites:
        fname = PUBLIC_SUITE_FILES[suite]
        path = suites_dir / fname
        if not path.is_file():
            raise FileNotFoundError(f"Benchmark suite file not found for {suite!r}: {path}")
        rows = read_jsonl(path)
        for row in rows:
            row.setdefault("suite", suite)
            if suite == "c6":
                row.setdefault("tag", str(row.get("subkind") or row.get("bucket") or "user_dict"))
        out[suite] = rows
    return out


def is_autochunk_session(row: dict[str, Any]) -> bool:
    return isinstance(row.get("chunks"), list) and len(row["chunks"]) > 0


def mechanical_checks(row: dict[str, Any], predicted: str, *, suite: str) -> dict[str, Any]:
    exp_primary, _ = canonical_expected(row.get("expected"))
    variants = expected_values(row.get("expected"), row.get("expected_variants"))
    out: dict[str, Any] = {}
    tag = str(row.get("tag") or "")
    if suite == "c3" and tag == "protected_code":
        spans = row.get("protected_spans")
        if not isinstance(spans, list) or not spans:
            spans = extract_protected_code_spans(exp_primary)
        out["protected_ok"] = protected_spans_preserved(exp_primary, predicted, spans)
        out["protected_spans_checked"] = len(spans)
    if suite == "c5":
        out["numeric_ok"] = numeric_spans_preserved(exp_primary, predicted, variants)
    if suite == "c6":
        dict_eval = evaluate_dict_row(row, predicted)
        if dict_eval is not None:
            out["dict_ok"] = bool(dict_eval["dict_ok"])
            out["expect_adopt"] = bool(dict_eval["expect_adopt"])
            out["noise_guard"] = str(row.get("bucket") or "") == "noise_guard"
    if suite == "c7":
        tgt = str(row.get("target_term") or "")
        forb = [str(t) for t in (row.get("forbidden_terms") or []) if t]
        tgt_ok = surface_matches_expected_exact(tgt, predicted) if tgt else True
        forb_ok = all(not surface_matches_expected_exact(fb, predicted) for fb in forb)
        out["terms_ok"] = bool(tgt_ok and forb_ok)
        if tag.startswith("terms_adopt"):
            out["terms_category"] = "adopt"
        elif tag == "terms_d_override":
            out["terms_category"] = "d_override"
        elif tag == "terms_prefix_trap":
            out["terms_category"] = "prefix_trap"
        else:
            out["terms_category"] = "reject"
    return out


def _score_record(
    *,
    item_id: str,
    suite: str,
    row: dict[str, Any],
    raw_input: str,
    expected: Any,
    expected_variants: Any,
    predicted: str,
    editing_context: dict[str, Any] | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exp_primary, _ = canonical_expected(expected)
    variants = expected_values(expected, expected_variants)
    fmt_err = detect_format_error(predicted)
    rec: dict[str, Any] = {
        "id": item_id,
        "suite": suite,
        "tag": str(row.get("tag") or ""),
        "domain": str(row.get("domain") or ""),
        "raw_input": raw_input,
        "expected": exp_primary,
        "expected_variants": variants,
        "predicted": predicted,
        "passed": is_pass_prediction(expected, predicted, variants),
        "width_norm_pass": is_width_norm_pass(expected, predicted, variants),
        "ci_nospace_pass": is_ci_nospace_pass(expected, predicted, variants),
        "min_cer": round(min_cer(variants, predicted), 6),
        "format_error": fmt_err,
        "editing_context": editing_context or {},
    }
    if extra:
        rec.update(extra)
    rec["mechanical"] = mechanical_checks(row, predicted, suite=suite)
    return rec


def post_convert(
    endpoint_url: str,
    raw_input: str,
    editing_context: dict[str, Any] | None = None,
    *,
    user_dictionary: list[dict[str, Any]] | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
    retries: int = 1,
) -> tuple[str, float]:
    parsed = urllib.parse.urlparse(endpoint_url.rstrip("/"))
    base_path = parsed.path.rstrip("/")
    if base_path.endswith("/v1/convert") or base_path.endswith("/convert"):
        paths = [base_path]
    else:
        paths = [f"{base_path}/v1/convert", f"{base_path}/convert"]
    host = parsed.hostname
    if not host:
        raise ValueError(f"Invalid endpoint URL: {endpoint_url!r}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    payload: dict[str, Any] = {"raw_input": raw_input}
    if editing_context:
        payload["editing_context"] = editing_context
    if user_dictionary:
        payload["user_dictionary"] = user_dictionary
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(retries + 1):
        for path in paths:
            t0 = time.perf_counter()
            conn = conn_cls(host, port, timeout=timeout)
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                raw_resp = resp.read()
                ms = (time.perf_counter() - t0) * 1000.0
                if resp.status in (404, 405) and path != paths[-1]:
                    continue
                if resp.status >= 400:
                    raise RuntimeError(
                        f"HTTP {resp.status} from {path}: {raw_resp.decode('utf-8', errors='replace')[:300]}"
                    )
                data = json.loads(raw_resp.decode("utf-8"))
                pred = (
                    data.get("text")
                    or data.get("predicted")
                    or data.get("output")
                    or data.get("result")
                    or ""
                )
                return str(pred), ms
            except Exception as exc:
                last_err = exc
            finally:
                conn.close()
        if attempt < retries:
            time.sleep(0.5)
    raise RuntimeError(f"Endpoint request failed for {endpoint_url}: {last_err}") from last_err


class CommandAdapter:
    """Line-delimited JSON stdin/stdout adapter for evaluating arbitrary local IMEs."""

    def __init__(self, command: str) -> None:
        self.argv = shlex.split(command)
        self.proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def convert(
        self,
        *,
        item_id: str,
        suite: str,
        raw_input: str,
        editing_context: dict[str, Any] | None,
        user_dictionary: list[dict[str, Any]] | None,
    ) -> tuple[str, float]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        kana_hira = romaji_to_kana_projection(raw_input)
        req = {
            "id": item_id,
            "suite": suite,
            "raw_input": raw_input,
            "kana_projection": kana_hira,
            "katakana_projection": hiragana_to_katakana(kana_hira),
            "editing_context": editing_context or {},
            "user_dictionary": user_dictionary or [],
        }
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        ms = (time.perf_counter() - t0) * 1000.0
        if not line:
            rc = self.proc.poll()
            raise RuntimeError(f"Command adapter terminated unexpectedly (rc={rc}) on id={item_id!r}")
        data = json.loads(line)
        pred = data.get("predicted", data.get("text", data.get("output", "")))
        return str(pred), ms

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        if self.proc.stdout:
            self.proc.stdout.close()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def _eval_autochunk_live(
    row: dict[str, Any],
    suite: str,
    convert_fn: Callable[[str, str, dict[str, Any], list[dict[str, Any]] | None], tuple[str, float]],
) -> dict[str, Any]:
    rid = str(row.get("id") or "")
    chunks = row.get("chunks") or []
    base_ctx = row.get("editing_context") if isinstance(row.get("editing_context"), dict) else {}
    before_base = str(base_ctx.get("before") or "")[-80:]
    user_dict = row.get("user_dictionary") if isinstance(row.get("user_dictionary"), list) else None
    committed = ""
    chunk_records: list[dict[str, Any]] = []
    for idx, ch in enumerate(chunks):
        craw = str(ch.get("raw_input") or "")
        trailing = str(ch.get("trailing_whitespace") or "")
        ctx: dict[str, Any] = {"before": (before_base + committed)[-80:], "after": ""}
        if base_ctx.get("app_name"):
            ctx["app_name"] = base_ctx["app_name"]
        if base_ctx.get("window_title"):
            ctx["window_title"] = base_ctx["window_title"]
        pred, ms = convert_fn(f"{rid}#c{idx}", craw, ctx, user_dict)
        chunk_records.append(
            _score_record(
                item_id=f"{rid}#c{idx}",
                suite=suite,
                row=row,
                raw_input=craw,
                expected=ch.get("expected", ""),
                expected_variants=ch.get("expected_variants"),
                predicted=pred,
                editing_context=ctx,
                extra={"chunk_index": idx, "latency_ms": round(ms, 2)},
            )
        )
        committed += pred + trailing
    return {
        "id": rid,
        "suite": suite,
        "tag": str(row.get("tag") or "autochunk"),
        "raw_input": str(row.get("raw_input") or ""),
        "expected": str(row.get("expected") or ""),
        "predicted": committed,
        "chunks": chunk_records,
        "all_chunks_passed": all(c["passed"] for c in chunk_records),
    }


def evaluate_endpoint(
    rows_by_suite: dict[str, list[dict[str, Any]]],
    endpoint_url: str,
    *,
    workers: int = 8,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> dict[str, list[dict[str, Any]]]:
    def _call(_item_id: str, raw_input: str, ctx: dict[str, Any], udict: list[dict[str, Any]] | None) -> tuple[str, float]:
        return post_convert(
            endpoint_url,
            raw_input,
            ctx or None,
            user_dictionary=udict,
            api_key=api_key,
            timeout=timeout,
        )

    def _eval_one(suite: str, row: dict[str, Any]) -> dict[str, Any]:
        if suite == "c4" and is_autochunk_session(row):
            return _eval_autochunk_live(row, suite, _call)
        rid = str(row.get("id") or "")
        raw_input = str(row.get("raw_input") or "")
        ctx = row.get("editing_context") if isinstance(row.get("editing_context"), dict) else {}
        udict = row.get("user_dictionary") if isinstance(row.get("user_dictionary"), list) else None
        pred, ms = _call(rid, raw_input, ctx, udict)
        return _score_record(
            item_id=rid,
            suite=suite,
            row=row,
            raw_input=raw_input,
            expected=row.get("expected", ""),
            expected_variants=row.get("expected_variants"),
            predicted=pred,
            editing_context=ctx,
            extra={"latency_ms": round(ms, 2)},
        )

    results: dict[str, list[dict[str, Any]]] = {}
    for suite, rows in rows_by_suite.items():
        if workers <= 1 or len(rows) <= 1:
            results[suite] = [_eval_one(suite, r) for r in rows]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results[suite] = list(ex.map(lambda r, s=suite: _eval_one(s, r), rows))
    return results


def evaluate_command(
    rows_by_suite: dict[str, list[dict[str, Any]]],
    command: str,
) -> dict[str, list[dict[str, Any]]]:
    adapter = CommandAdapter(command)
    try:
        results: dict[str, list[dict[str, Any]]] = {}
        for suite, rows in rows_by_suite.items():
            out: list[dict[str, Any]] = []
            for row in rows:
                if suite == "c4" and is_autochunk_session(row):
                    out.append(
                        _eval_autochunk_live(
                            row,
                            suite,
                            lambda iid, raw, ctx, udict, s=suite: adapter.convert(
                                item_id=iid,
                                suite=s,
                                raw_input=raw,
                                editing_context=ctx,
                                user_dictionary=udict,
                            ),
                        )
                    )
                    continue
                rid = str(row.get("id") or "")
                raw_input = str(row.get("raw_input") or "")
                ctx = row.get("editing_context") if isinstance(row.get("editing_context"), dict) else {}
                udict = row.get("user_dictionary") if isinstance(row.get("user_dictionary"), list) else None
                pred, ms = adapter.convert(
                    item_id=rid,
                    suite=suite,
                    raw_input=raw_input,
                    editing_context=ctx,
                    user_dictionary=udict,
                )
                out.append(
                    _score_record(
                        item_id=rid,
                        suite=suite,
                        row=row,
                        raw_input=raw_input,
                        expected=row.get("expected", ""),
                        expected_variants=row.get("expected_variants"),
                        predicted=pred,
                        editing_context=ctx,
                        extra={"latency_ms": round(ms, 2)},
                    )
                )
            results[suite] = out
        return results
    finally:
        adapter.close()


def evaluate_from_predictions(
    rows_by_suite: dict[str, list[dict[str, Any]]],
    predictions_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    pred_rows = read_jsonl(predictions_path)
    by_id: dict[str, dict[str, Any]] = {
        str(r.get("id") or ""): r for r in pred_rows if r.get("id")
    }

    def _check_optional_alignment(rid: str, expected_raw: str, expected_out: str, pr: dict[str, Any]) -> None:
        if "raw_input" in pr and str(pr.get("raw_input") or "") != expected_raw:
            raise ValueError(f"Prediction raw_input mismatch for id={rid!r}")
        if "expected" in pr and str(pr.get("expected") or "") != expected_out:
            raise ValueError(f"Prediction expected mismatch for id={rid!r}")

    results: dict[str, list[dict[str, Any]]] = {}
    for suite, rows in rows_by_suite.items():
        out: list[dict[str, Any]] = []
        for row in rows:
            rid = str(row.get("id") or "")
            if suite == "c4" and is_autochunk_session(row):
                orig_chunks = row.get("chunks") or []
                pr = by_id.get(rid)
                chunk_preds: list[str] = []
                if pr is not None and isinstance(pr.get("chunks"), list):
                    _check_optional_alignment(rid, str(row.get("raw_input") or ""), str(row.get("expected") or ""), pr)
                    if len(pr["chunks"]) != len(orig_chunks):
                        raise ValueError(f"Chunk count mismatch for id={rid!r}")
                    for idx, (oc, pc) in enumerate(zip(orig_chunks, pr["chunks"])):
                        if not isinstance(pc, dict):
                            raise ValueError(f"Chunk prediction must be an object for id={rid}#c{idx}")
                        _check_optional_alignment(
                            f"{rid}#c{idx}", str(oc.get("raw_input") or ""), str(oc.get("expected") or ""), pc
                        )
                        chunk_preds.append(str(pc.get("predicted", pc.get("prediction", pc.get("output", "")))))
                else:
                    for idx, oc in enumerate(orig_chunks):
                        cpr = by_id.get(f"{rid}#c{idx}")
                        if cpr is None:
                            raise KeyError(f"Missing prediction for autochunk session id={rid!r} (chunk {idx})")
                        _check_optional_alignment(
                            f"{rid}#c{idx}", str(oc.get("raw_input") or ""), str(oc.get("expected") or ""), cpr
                        )
                        chunk_preds.append(str(cpr.get("predicted", cpr.get("output", ""))))

                base_ctx = row.get("editing_context") if isinstance(row.get("editing_context"), dict) else {}
                before_base = str(base_ctx.get("before") or "")[-80:]
                committed = ""
                chunk_records: list[dict[str, Any]] = []
                for idx, (oc, pred) in enumerate(zip(orig_chunks, chunk_preds)):
                    ctx = {"before": (before_base + committed)[-80:], "after": ""}
                    chunk_records.append(
                        _score_record(
                            item_id=f"{rid}#c{idx}",
                            suite=suite,
                            row=row,
                            raw_input=str(oc.get("raw_input") or ""),
                            expected=oc.get("expected", ""),
                            expected_variants=oc.get("expected_variants"),
                            predicted=pred,
                            editing_context=ctx,
                            extra={"chunk_index": idx},
                        )
                    )
                    committed += pred + str(oc.get("trailing_whitespace") or "")
                out.append(
                    {
                        "id": rid,
                        "suite": suite,
                        "tag": str(row.get("tag") or "autochunk"),
                        "raw_input": str(row.get("raw_input") or ""),
                        "expected": str(row.get("expected") or ""),
                        "predicted": committed,
                        "chunks": chunk_records,
                        "all_chunks_passed": all(c["passed"] for c in chunk_records),
                    }
                )
                continue

            pr = by_id.get(rid)
            if pr is None:
                raise KeyError(f"Missing prediction for id={rid!r} (suite={suite})")
            _check_optional_alignment(rid, str(row.get("raw_input") or ""), str(row.get("expected") or ""), pr)
            pred = str(pr.get("predicted", pr.get("output", pr.get("text", ""))))
            ctx = row.get("editing_context") if isinstance(row.get("editing_context"), dict) else {}
            out.append(
                _score_record(
                    item_id=rid,
                    suite=suite,
                    row=row,
                    raw_input=str(row.get("raw_input") or ""),
                    expected=row.get("expected", ""),
                    expected_variants=row.get("expected_variants"),
                    predicted=pred,
                    editing_context=ctx,
                )
            )
        results[suite] = out
    return results


def expand_items(predictions: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for suite, rows in predictions.items():
        items: list[dict[str, Any]] = []
        for row in rows:
            if suite == "c4" and row.get("chunks"):
                items.extend(row["chunks"])
            else:
                items.append(row)
        out[suite] = items
    return out


def _rate(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def score_items(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    passed = sum(1 for it in items if it.get("passed"))
    wn_pass = sum(1 for it in items if it.get("width_norm_pass"))
    ci_pass = sum(1 for it in items if it.get("ci_nospace_pass"))
    fmt_err = sum(1 for it in items if it.get("format_error") is not None)
    cer_sum = sum(float(it.get("min_cer", 0.0)) for it in items)

    mech: collections.Counter[str] = collections.Counter()
    for it in items:
        m = it.get("mechanical") if isinstance(it.get("mechanical"), dict) else {}
        if "protected_ok" in m:
            mech["protected_checked"] += 1
            if m["protected_ok"]:
                mech["protected_ok"] += 1
        if "numeric_ok" in m:
            mech["numeric_checked"] += 1
            if m["numeric_ok"]:
                mech["numeric_ok"] += 1
        if "dict_ok" in m:
            mech["dict_checked"] += 1
            if m["dict_ok"]:
                mech["dict_ok"] += 1
            if m.get("expect_adopt"):
                mech["adopt_checked"] += 1
                if m["dict_ok"]:
                    mech["adopt_ok"] += 1
            else:
                mech["reject_checked"] += 1
                if m["dict_ok"]:
                    mech["reject_ok"] += 1
        if "terms_ok" in m:
            mech["terms_checked"] += 1
            if m["terms_ok"]:
                mech["terms_ok"] += 1

    mech_summary: dict[str, Any] = {}
    if mech["protected_checked"]:
        mech_summary["protected_code_rate_pct"] = _rate(mech["protected_ok"], mech["protected_checked"])
    if mech["numeric_checked"]:
        mech_summary["numeric_fidelity_rate_pct"] = _rate(mech["numeric_ok"], mech["numeric_checked"])
    if mech["dict_checked"]:
        mech_summary["dict_accuracy_pct"] = _rate(mech["dict_ok"], mech["dict_checked"])
        if mech["adopt_checked"]:
            mech_summary["dict_adopt_rate_pct"] = _rate(mech["adopt_ok"], mech["adopt_checked"])
        if mech["reject_checked"]:
            mech_summary["dict_reject_rate_pct"] = _rate(mech["reject_ok"], mech["reject_checked"])
    if mech["terms_checked"]:
        mech_summary["terms_accuracy_pct"] = _rate(mech["terms_ok"], mech["terms_checked"])

    return {
        "n": n,
        "pass_count": passed,
        "pass_rate_pct": _rate(passed, n),
        "width_norm_pass_rate_pct": _rate(wn_pass, n),
        "ci_nospace_pass_rate_pct": _rate(ci_pass, n),
        "min_cer_pct": round(100.0 * cer_sum / n, 2) if n else 0.0,
        "format_error_count": fmt_err,
        "mechanical": mech_summary,
    }


def summarize_predictions(predictions: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    expanded = expand_items(predictions)
    per_suite: dict[str, Any] = {}
    all_items: list[dict[str, Any]] = []
    for suite, items in expanded.items():
        all_items.extend(items)
        by_tag_map: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for it in items:
            by_tag_map[str(it.get("tag") or "default")].append(it)
        per_suite[suite] = {
            **score_items(items),
            "by_tag": {tag: score_items(sub) for tag, sub in sorted(by_tag_map.items())},
        }
    return {
        "overall": score_items(all_items),
        "suites": per_suite,
    }


def compare_predictions(
    candidate: dict[str, list[dict[str, Any]]],
    baseline: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    cand_exp = expand_items(candidate)
    base_exp = expand_items(baseline)
    per_suite: dict[str, Any] = {}
    total_wins = 0
    total_losses = 0
    total_n = 0
    for suite in cand_exp:
        if suite not in base_exp:
            continue
        base_by_id = {str(it.get("id") or ""): it for it in base_exp[suite]}
        wins = 0
        losses = 0
        matched = 0
        for it in cand_exp[suite]:
            bit = base_by_id.get(str(it.get("id") or ""))
            if bit is None:
                continue
            matched += 1
            cp = bool(it.get("passed"))
            bp = bool(bit.get("passed"))
            if cp and not bp:
                wins += 1
            elif bp and not cp:
                losses += 1
        total_wins += wins
        total_losses += losses
        total_n += matched
        per_suite[suite] = {
            "n": matched,
            "wins": wins,
            "losses": losses,
            "pass_delta_pt": round(100.0 * (wins - losses) / matched, 2) if matched else 0.0,
            "mcnemar_p": exact_mcnemar_p(wins, losses),
        }
    return {
        "overall": {
            "n": total_n,
            "wins": total_wins,
            "losses": total_losses,
            "pass_delta_pt": round(100.0 * (total_wins - total_losses) / total_n, 2) if total_n else 0.0,
            "mcnemar_p": exact_mcnemar_p(total_wins, total_losses),
        },
        "suites": per_suite,
    }


def format_markdown_report(
    summary: dict[str, Any],
    *,
    comparison: dict[str, Any] | None = None,
) -> str:
    lines = [
        "# typeret-benchmark Evaluation Report",
        "",
        "| Suite | N | Pass (%) | Width-Norm (%) | MinCER (%) | Format Err |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    overall = summary["overall"]
    lines.append(
        f"| **overall** | {overall['n']} | **{overall['pass_rate_pct']:.2f}** | "
        f"{overall['width_norm_pass_rate_pct']:.2f} | {overall['min_cer_pct']:.2f} | "
        f"{overall['format_error_count']} |"
    )
    for suite, data in summary["suites"].items():
        lines.append(
            f"| {suite} | {data['n']} | {data['pass_rate_pct']:.2f} | "
            f"{data['width_norm_pass_rate_pct']:.2f} | {data['min_cer_pct']:.2f} | "
            f"{data['format_error_count']} |"
        )
    if comparison is not None:
        lines.extend([
            "",
            "## Paired Comparison vs Baseline",
            "",
            "| Suite | N | +Wins / -Losses | Pass Δ (pt) | McNemar p |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        ov = comparison["overall"]
        lines.append(
            f"| **overall** | {ov['n']} | +{ov['wins']} / -{ov['losses']} | "
            f"{ov['pass_delta_pt']:+.2f} | {ov['mcnemar_p']:.4f} |"
        )
        for suite, comp in comparison["suites"].items():
            lines.append(
                f"| {suite} | {comp['n']} | +{comp['wins']} / -{comp['losses']} | "
                f"{comp['pass_delta_pt']:+.2f} | {comp['mcnemar_p']:.4f} |"
            )
    return "\n".join(lines) + "\n"
