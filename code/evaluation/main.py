"""Evaluator for generated campaign plans, sample comparisons, and token usage reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from calculator import compute_case_metrics
from checker import validate_output_row
from data_layer import MarketingDataLayer

# Estimated per-1M-token USD rates for Gemini Flash (update if pricing changes)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
}


def _alloc_map(alloc_json: str) -> dict[tuple[str, str], float]:
    items = json.loads(alloc_json)
    out: dict[tuple[str, str], float] = defaultdict(float)
    for item in items:
        sc = (item.get("scope") or {}).get("scope_id", "")
        ad = item.get("ad_variant_id", "")
        out[(sc, ad)] += round(float(item.get("allocation_usd", 0)), 2)
    return dict(out)


def _compare_to_sample(gen_row: dict[str, Any], ref_row: dict[str, Any]) -> dict[str, Any]:
    gen_alloc = _alloc_map(gen_row["allocations_json"])
    ref_alloc = _alloc_map(ref_row["allocations_json"])
    alloc_match = gen_alloc == ref_alloc

    gen_unalloc = round(float(gen_row["unallocated_budget_usd"]), 2)
    ref_unalloc = round(float(ref_row["unallocated_budget_usd"]), 2)
    unalloc_match = abs(gen_unalloc - ref_unalloc) < 1e-4

    gen_comps = json.loads(gen_row["comparisons_json"])
    ref_comps = json.loads(ref_row["comparisons_json"])
    gen_comp_statuses = sorted(c.get("status", "") for c in gen_comps)
    ref_comp_statuses = sorted(c.get("status", "") for c in ref_comps)
    comp_structure_match = gen_comp_statuses == ref_comp_statuses

    gen_creatives = json.loads(gen_row["creative_recommendations_json"])
    ref_creatives = json.loads(ref_row["creative_recommendations_json"])
    creative_presence_match = (len(gen_creatives) > 0) == (len(ref_creatives) > 0)

    return {
        "alloc_match": alloc_match,
        "unalloc_match": unalloc_match,
        "gen_alloc": gen_alloc,
        "ref_alloc": ref_alloc,
        "gen_unalloc": gen_unalloc,
        "ref_unalloc": ref_unalloc,
        "comp_structure_match": comp_structure_match,
        "gen_comp_statuses": gen_comp_statuses,
        "ref_comp_statuses": ref_comp_statuses,
        "creative_presence_match": creative_presence_match,
    }


def evaluate_run(
    output_csv: Path,
    input_csv: str,
    dataset_dir: Path,
    sample_output_csv: Path,
    traces_path: Path,
    eval_md_path: Path,
    usage_md_path: Path,
) -> dict[str, Any]:
    """Evaluate generated outputs and write evaluation.md and usage_report.md."""
    with output_csv.open("r", encoding="utf-8", newline="") as f:
        gen_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    ref_rows: dict[str, dict[str, Any]] = {}
    if sample_output_csv.exists():
        with sample_output_csv.open("r", encoding="utf-8", newline="") as f:
            ref_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    traces: dict[str, dict[str, Any]] = {}
    if traces_path.exists():
        with traces_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    traces[rec["case_id"]] = rec

    results: list[dict[str, Any]] = []
    with MarketingDataLayer(dataset_dir) as dl:
        req_by_id = {r["case_id"]: r for r in dl.load_requests(input_csv)}

        for cid, gen_row in gen_rows.items():
            req = req_by_id[cid]
            ev = dl.get_case_evidence(req)
            computed = compute_case_metrics(ev)
            checker_errs = validate_output_row(gen_row, ev, computed)

            # Check reasoning: primary/secondary values in decision_metrics_json
            metric_diffs: list[str] = []
            try:
                dms = json.loads(gen_row["decision_metrics_json"])
            except json.JSONDecodeError:
                dms = []
            for dm in dms:
                if not isinstance(dm, dict):
                    continue
                scope_val = dm.get("scope")
                sc = scope_val.get("scope_id") if isinstance(scope_val, dict) else scope_val
                ad = dm.get("ad_variant_id")
                vm = computed.get((sc, ad))
                if vm is None:
                    continue
                gp, cp = dm.get("primary") or {}, vm.primary
                if gp.get("status") != cp.get("status"):
                    metric_diffs.append(f"({sc},{ad}) p.status {gp.get('status')}!={cp.get('status')}")
                if cp.get("value") is not None and gp.get("value") is not None:
                    if abs(float(gp["value"]) - float(cp["value"])) > 0.05:
                        metric_diffs.append(f"({sc},{ad}) p.value {gp.get('value')}!={cp.get('value')}")

            sample_cmp = _compare_to_sample(gen_row, ref_rows[cid]) if cid in ref_rows else None

            if checker_errs:
                verdict = "FAIL"
            elif sample_cmp and (not sample_cmp["alloc_match"] or not sample_cmp["unalloc_match"]):
                verdict = "WARN"
            elif metric_diffs:
                verdict = "WARN"
            else:
                verdict = "PASS"

            results.append(
                {
                    "case_id": cid,
                    "verdict": verdict,
                    "checker_errors": checker_errs,
                    "metric_diffs": metric_diffs,
                    "sample_cmp": sample_cmp,
                    "trace": traces.get(cid, {}),
                }
            )

    # Write evaluation.md
    pass_cnt = sum(1 for r in results if r["verdict"] == "PASS")
    warn_cnt = sum(1 for r in results if r["verdict"] == "WARN")
    fail_cnt = sum(1 for r in results if r["verdict"] == "FAIL")

    eval_lines = [
        "# Evaluation Report",
        "",
        f"- **Evaluated cases:** {len(results)}",
        f"- **PASS:** {pass_cnt} | **WARN:** {warn_cnt} | **FAIL:** {fail_cnt}",
        f"- **Output file:** `{output_csv}`",
        "",
        "| Case ID | Verdict | Checker Errors | Metric Diffs | Alloc Match (Sample) | Unalloc Match (Sample) | Comp / Creative Match |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for r in results:
        sc = r["sample_cmp"]
        alloc_s = str(sc["alloc_match"]) if sc else "N/A"
        unalloc_s = str(sc["unalloc_match"]) if sc else "N/A"
        cc_s = f"{sc['comp_structure_match']} / {sc['creative_presence_match']}" if sc else "N/A"
        eval_lines.append(
            f"| {r['case_id']} | {r['verdict']} | {len(r['checker_errors'])} | {len(r['metric_diffs'])} | {alloc_s} | {unalloc_s} | {cc_s} |"
        )

    eval_lines.append("")
    eval_lines.append("## Per-Case Details")
    eval_lines.append("")
    for r in results:
        sc = r["sample_cmp"]
        eval_lines.append(f"### {r['case_id']} — {r['verdict']}")
        eval_lines.append(f"- **Evidence & Decision (Checker):** {len(r['checker_errors'])} errors" + (f": {r['checker_errors']}" if r["checker_errors"] else " (passed)"))
        eval_lines.append(f"- **Reasoning (Metrics):** {len(r['metric_diffs'])} diffs" + (f": {r['metric_diffs']}" if r["metric_diffs"] else " (passed)"))
        if sc:
            eval_lines.append(
                f"- **Sample Comparison:** alloc_match={sc['alloc_match']} (got {sc['gen_alloc']} vs sample {sc['ref_alloc']}), "
                f"unalloc_match={sc['unalloc_match']} (got {sc['gen_unalloc']} vs sample {sc['ref_unalloc']}), "
                f"comp_statuses={sc['gen_comp_statuses']} vs {sc['ref_comp_statuses']}, "
                f"creative_presence_match={sc['creative_presence_match']}"
            )
        eval_lines.append("")

    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md_path.write_text("\n".join(eval_lines), encoding="utf-8", newline="\n")

    # Write usage_report.md
    by_model: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0})
    for r in results:
        tr = r["trace"]
        if not tr:
            continue
        m = tr.get("model", "unknown")
        by_model[m]["calls"] += int(tr.get("calls", 0))
        by_model[m]["in"] += int(tr.get("input_tokens", 0))
        by_model[m]["out"] += int(tr.get("output_tokens", 0))

    n_cases = max(1, len(results))
    tot_calls = sum(v["calls"] for v in by_model.values())
    tot_in = sum(v["in"] for v in by_model.values())
    tot_out = sum(v["out"] for v in by_model.values())
    tot_tokens = tot_in + tot_out

    tot_cost = 0.0
    usage_lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Requests evaluated:** {len(results)}",
        f"- **Total model calls:** {tot_calls}",
        f"- **Total input tokens:** {tot_in:,}",
        f"- **Total output tokens:** {tot_out:,}",
        f"- **Total tokens:** {tot_tokens:,}",
        f"- **Average tokens per request:** {tot_tokens / n_cases:,.1f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider / Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, stats in sorted(by_model.items()):
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_name, (0.15, 0.60))
        cost = (stats["in"] / 1_000_000.0) * in_rate + (stats["out"] / 1_000_000.0) * out_rate
        tot_cost += cost
        mtot = stats["in"] + stats["out"]
        provider = "Groq" if "gpt-oss" in model_name else "Google Gemini"
        usage_lines.append(
            f"| {provider} (`{model_name}`) | {stats['calls']} | {stats['in']:,} | {stats['out']:,} | {mtot:,} | ${cost:.4f} |"
        )

    usage_lines.extend(
        [
            "",
            f"- **Estimated total cost:** ${tot_cost:.4f}",
            f"- **Estimated cost per request:** ${tot_cost / n_cases:.5f}",
            "- *Note: Cost estimated at \$0.15 / 1M input tokens and \$0.60 / 1M output tokens.*",
        ]
    )
    usage_md_path.write_text("\n".join(usage_lines), encoding="utf-8", newline="\n")

    return {
        "evaluated": len(results),
        "pass": pass_cnt,
        "warn": warn_cnt,
        "fail": fail_cnt,
        "total_calls": tot_calls,
        "total_tokens": tot_tokens,
        "estimated_cost_usd": round(tot_cost, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated campaign outputs.")
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"), help="Generated CSV to evaluate")
    parser.add_argument("--input", default="marketing_requests.csv", help="Requests CSV in dataset/")
    parser.add_argument("--dataset-dir", default=str(REPO_ROOT / "dataset"), help="Dataset directory")
    parser.add_argument(
        "--sample-output",
        default=str(REPO_ROOT / "dataset" / "sample_output.csv"),
        help="Reference sample_output.csv path",
    )
    parser.add_argument(
        "--traces",
        default=str(EVAL_DIR / "traces.jsonl"),
        help="Traces JSONL path",
    )
    parser.add_argument("--eval-md", default=str(EVAL_DIR / "evaluation.md"), help="Output evaluation.md")
    parser.add_argument("--usage-md", default=str(EVAL_DIR / "usage_report.md"), help="Output usage_report.md")
    args = parser.parse_args()

    summary = evaluate_run(
        output_csv=Path(args.output),
        input_csv=args.input,
        dataset_dir=Path(args.dataset_dir),
        sample_output_csv=Path(args.sample_output),
        traces_path=Path(args.traces),
        eval_md_path=Path(args.eval_md),
        usage_md_path=Path(args.usage_md),
    )
    print("Evaluation summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
