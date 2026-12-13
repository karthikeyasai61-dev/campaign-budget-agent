"""Entrypoint for running the campaign planning agent and saving incremental progress."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent
from data_layer import MarketingDataLayer

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def load_completed_case_ids(output_path: Path) -> set[str]:
    """Read already-completed case_ids from an existing output CSV."""
    if not output_path.exists():
        return set()
    completed: set[str] = set()
    with output_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cid = row.get("case_id")
            if cid:
                completed.add(cid)
    return completed


def _is_fallback_case(row: dict[str, Any] | None, trace: dict[str, Any] | None) -> bool:
    if trace is not None and "used_fallback" in trace:
        return bool(trace["used_fallback"])
    if row is not None:
        try:
            refs = json.loads(row.get("evidence_refs_json") or "[]")
            if refs and isinstance(refs[0], dict) and str(refs[0].get("detail", "")).startswith("Budget $"):
                return True
        except json.JSONDecodeError:
            pass
    return False


def _save_full_state(
    output_path: Path,
    traces_path: Path,
    ordered_ids: list[str],
    rows_by_id: dict[str, dict[str, Any]],
    traces_by_id: dict[str, dict[str, Any]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for cid in ordered_ids:
            if cid in rows_by_id:
                writer.writerow(rows_by_id[cid])
        csv_f.flush()
    with traces_path.open("w", encoding="utf-8", newline="\n") as trace_f:
        for cid in ordered_ids:
            if cid in traces_by_id:
                trace_f.write(json.dumps(traces_by_id[cid], ensure_ascii=False) + "\n")
        trace_f.flush()


def run_pipeline(
    input_csv: str = "marketing_requests.csv",
    output_path: Path = REPO_ROOT / "output.csv",
    dataset_dir: Path = REPO_ROOT / "dataset",
    traces_path: Path = CODE_DIR / "evaluation" / "traces.jsonl",
    delay_seconds: float = 0.5,
    limit: int | None = None,
    resume: bool = False,
    only_fallback: bool = False,
) -> dict[str, Any]:
    """Run the agent over requests, saving CSV rows and traces after every case."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    traces_path.parent.mkdir(parents=True, exist_ok=True)

    agent = CampaignAgent(dataset_dir=dataset_dir)
    processed = 0
    skipped = 0

    with MarketingDataLayer(dataset_dir) as dl:
        requests = dl.load_requests(input_csv)
        if limit is not None:
            requests = requests[:limit]

        if only_fallback:
            rows_by_id: dict[str, dict[str, Any]] = {}
            if output_path.exists():
                with output_path.open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        rows_by_id[r["case_id"]] = r
            traces_by_id: dict[str, dict[str, Any]] = {}
            if traces_path.exists():
                with traces_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            tr = json.loads(line)
                            traces_by_id[tr["case_id"]] = tr

            ordered_ids = [r["case_id"] for r in requests]
            target_reqs = [
                r for r in requests if _is_fallback_case(rows_by_id.get(r["case_id"]), traces_by_id.get(r["case_id"]))
            ]
            skipped = len(requests) - len(target_reqs)
            total = len(target_reqs)

            for idx, req in enumerate(target_reqs):
                cid = req["case_id"]
                t0 = time.time()
                before_calls = agent.usage_totals["calls"]
                before_in = agent.usage_totals["input_tokens"]
                before_out = agent.usage_totals["output_tokens"]

                ev = dl.get_case_evidence(req)
                row, errs, retries = agent.solve_case(ev)
                used_fb = bool(agent.last_case_meta.get("used_fallback", False))
                fb_reason = str(agent.last_case_meta.get("fallback_reason") or "")

                if not used_fb and not errs:
                    rows_by_id[cid] = row
                    traces_by_id[cid] = {
                        "case_id": cid,
                        "campaign_id": req["campaign_id"],
                        "model": agent.model_name,
                        "calls": agent.usage_totals["calls"] - before_calls,
                        "input_tokens": agent.usage_totals["input_tokens"] - before_in,
                        "output_tokens": agent.usage_totals["output_tokens"] - before_out,
                        "retries": retries,
                        "used_fallback": False,
                        "fallback_reason": None,
                        "checker_errors": [],
                        "elapsed_sec": round(time.time() - t0, 2),
                    }
                    _save_full_state(output_path, traces_path, ordered_ids, rows_by_id, traces_by_id)
                    processed += 1
                    tr = traces_by_id[cid]
                    print(
                        f"[{idx + 1}/{total}] {cid}: REPLACED (retries={retries}, errs=0, "
                        f"model={tr['model']}, in={tr['input_tokens']}, "
                        f"out={tr['output_tokens']}, elapsed={tr['elapsed_sec']}s)",
                        flush=True,
                    )
                else:
                    print(
                        f"[{idx + 1}/{total}] {cid}: KEPT_EXISTING (used_fallback={used_fb}, errs={len(errs)})",
                        flush=True,
                    )
                    if "All fallback models exhausted" in fb_reason:
                        print(
                            f"Stopping cleanly: all models hit quota. "
                            f"Replaced {processed} of {total}; {total - processed} remain.",
                            flush=True,
                        )
                        break

                if delay_seconds > 0 and idx < total - 1:
                    time.sleep(delay_seconds)
        else:
            completed_ids = load_completed_case_ids(output_path) if resume else set()
            csv_mode = "a" if (resume and output_path.exists() and output_path.stat().st_size > 0) else "w"
            trace_mode = "a" if (resume and traces_path.exists()) else "w"

            with (
                output_path.open(csv_mode, encoding="utf-8", newline="") as csv_f,
                traces_path.open(trace_mode, encoding="utf-8", newline="\n") as trace_f,
            ):
                writer = csv.DictWriter(csv_f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
                if csv_mode == "w":
                    writer.writeheader()
                    csv_f.flush()

                total = len(requests)
                for idx, req in enumerate(requests):
                    cid = req["case_id"]
                    if cid in completed_ids:
                        skipped += 1
                        continue

                    t0 = time.time()
                    before_calls = agent.usage_totals["calls"]
                    before_in = agent.usage_totals["input_tokens"]
                    before_out = agent.usage_totals["output_tokens"]

                    ev = dl.get_case_evidence(req)
                    row, errs, retries = agent.solve_case(ev)

                    writer.writerow(row)
                    csv_f.flush()

                    trace_rec = {
                        "case_id": cid,
                        "campaign_id": req["campaign_id"],
                        "model": agent.model_name,
                        "calls": agent.usage_totals["calls"] - before_calls,
                        "input_tokens": agent.usage_totals["input_tokens"] - before_in,
                        "output_tokens": agent.usage_totals["output_tokens"] - before_out,
                        "retries": retries,
                        "used_fallback": agent.last_case_meta.get("used_fallback", False),
                        "fallback_reason": agent.last_case_meta.get("fallback_reason"),
                        "checker_errors": errs,
                        "elapsed_sec": round(time.time() - t0, 2),
                    }
                    trace_f.write(json.dumps(trace_rec, ensure_ascii=False) + "\n")
                    trace_f.flush()

                    processed += 1
                    print(
                        f"[{idx + 1}/{total}] {cid}: retries={retries}, errs={len(errs)}, "
                        f"in={trace_rec['input_tokens']}, out={trace_rec['output_tokens']}, "
                        f"elapsed={trace_rec['elapsed_sec']}s",
                        flush=True,
                    )

                    if delay_seconds > 0 and idx < total - 1:
                        time.sleep(delay_seconds)

    return {
        "model": agent.model_name,
        "processed": processed,
        "skipped": skipped,
        "usage_totals": agent.usage_totals,
        "output_path": str(output_path),
        "traces_path": str(traces_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run marketing campaign allocation agent.")
    parser.add_argument("--input", default="marketing_requests.csv", help="CSV filename in dataset/")
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"), help="Output CSV path")
    parser.add_argument("--dataset-dir", default=str(REPO_ROOT / "dataset"), help="Dataset directory")
    parser.add_argument(
        "--traces-path",
        default=str(CODE_DIR / "evaluation" / "traces.jsonl"),
        help="JSONL path for per-case traces and token usage",
    )
    parser.add_argument("--delay", type=float, default=0.5, help="Delay in seconds between cases")
    parser.add_argument("--limit", type=int, default=None, help="Max cases to process")
    parser.add_argument("--resume", action="store_true", help="Skip cases already in output CSV")
    parser.add_argument(
        "--only-fallback",
        action="store_true",
        help="Re-run only deterministic/fallback cases in output CSV",
    )
    args = parser.parse_args()

    summary = run_pipeline(
        input_csv=args.input,
        output_path=Path(args.output),
        dataset_dir=Path(args.dataset_dir),
        traces_path=Path(args.traces_path),
        delay_seconds=args.delay,
        limit=args.limit,
        resume=args.resume,
        only_fallback=args.only_fallback,
    )
    print("Run summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
