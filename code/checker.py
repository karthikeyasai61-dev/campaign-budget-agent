"""Deterministic post-check validator for campaign plans."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from calculator import VariantMetrics
from data_layer import CaseEvidence

JSON_ARRAY_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


def validate_output_row(
    row: dict[str, Any],
    evidence: CaseEvidence,
    computed_metrics: dict[tuple[str, str], VariantMetrics],
) -> list[str]:
    """Return a list of validation errors for a single output row (empty if valid)."""
    errors: list[str] = []
    req = evidence.request
    case_id = req["case_id"]
    budget_usd = float(req["budget_usd"])

    if row.get("case_id") != case_id:
        errors.append(f"case_id mismatch: expected {case_id}, got {row.get('case_id')}")

    parsed: dict[str, list[dict[str, Any]]] = {}
    for col in JSON_ARRAY_COLUMNS:
        raw = row.get(col)
        if isinstance(raw, list):
            parsed[col] = raw
        elif isinstance(raw, str):
            try:
                val = json.loads(raw)
                if not isinstance(val, list):
                    errors.append(f"{col} must be a JSON array")
                    parsed[col] = []
                else:
                    parsed[col] = val
            except json.JSONDecodeError as exc:
                errors.append(f"{col} is invalid JSON: {exc}")
                parsed[col] = []
        else:
            errors.append(f"{col} must be a JSON array or string")
            parsed[col] = []

    if not str(row.get("rationale", "")).strip():
        errors.append("rationale must be non-empty")

    # Budget reconciliation
    try:
        unallocated = float(row["unallocated_budget_usd"])
    except (KeyError, TypeError, ValueError):
        errors.append("unallocated_budget_usd must be numeric")
        unallocated = -1.0

    if unallocated < -1e-6:
        errors.append(f"unallocated_budget_usd cannot be negative: {unallocated}")

    allocs = parsed["allocations_json"]
    scope_by_id = {s["scope_id"]: s for s in evidence.client_scopes}
    campaign_ad_ids = {a["ad_id"] for a in evidence.ads if a["ad_source"] == "campaign"}
    ad_limit_by_pair = {(lim["scope_id"], lim["ad_id"]): lim for lim in evidence.ad_limits}

    total_alloc = 0.0
    scope_totals: dict[str, float] = defaultdict(float)

    for idx, alloc in enumerate(allocs):
        ad_id = alloc.get("ad_variant_id")
        scope_obj = alloc.get("scope") or {}
        scope_id = scope_obj.get("scope_id")
        try:
            amt = float(alloc.get("allocation_usd"))
        except (TypeError, ValueError):
            errors.append(f"allocations_json[{idx}] has non-numeric allocation_usd")
            continue

        if amt < 0:
            errors.append(f"allocations_json[{idx}] has negative allocation_usd: {amt}")

        total_alloc += amt
        if scope_id:
            scope_totals[scope_id] += amt

        if ad_id not in campaign_ad_ids:
            errors.append(f"allocations_json[{idx}] ad_variant_id {ad_id!r} is not a campaign ad")

        scope = scope_by_id.get(scope_id)
        if scope is None:
            errors.append(f"allocations_json[{idx}] unknown scope_id {scope_id!r}")
        elif scope["eligible"] != 1:
            errors.append(f"allocations_json[{idx}] scope_id {scope_id!r} is not eligible (eligible={scope['eligible']})")

        ad_lim = ad_limit_by_pair.get((scope_id, ad_id))
        if ad_lim is not None and ad_lim["max_spend_usd"] is not None:
            if amt > float(ad_lim["max_spend_usd"]) + 1e-6:
                errors.append(
                    f"allocations_json[{idx}] ({scope_id}, {ad_id}) allocation {amt} exceeds ad_limit {ad_lim['max_spend_usd']}"
                )

        vm = computed_metrics.get((scope_id, ad_id))
        if vm is not None and vm.secondary.get("meets_limit") is False:
            errors.append(
                f"allocations_json[{idx}] ({scope_id}, {ad_id}) violates secondary limit "
                f"({vm.secondary['value']}% vs {vm.secondary['operator']} {vm.secondary['limit']}%)"
            )

    for scope_id, stotal in scope_totals.items():
        scope = scope_by_id.get(scope_id)
        if scope is not None and scope["max_spend_usd"] is not None:
            if stotal > float(scope["max_spend_usd"]) + 1e-6:
                errors.append(
                    f"Total allocation in {scope_id} ({stotal}) exceeds scope max_spend_usd ({scope['max_spend_usd']})"
                )

    if unallocated >= 0 and abs((total_alloc + unallocated) - budget_usd) > 1e-4:
        errors.append(
            f"Budget mismatch: allocations ({total_alloc}) + unallocated ({unallocated}) != budget ({budget_usd})"
        )

    # Evidence source_id validation
    for idx, ref in enumerate(parsed["evidence_refs_json"]):
        sid = ref.get("source_id")
        if sid not in evidence.valid_source_ids:
            errors.append(f"evidence_refs_json[{idx}] unknown source_id {sid!r}")

    return errors
