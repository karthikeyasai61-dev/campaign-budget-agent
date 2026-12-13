"""Deterministic metric, secondary-limit, and spend-bound calculator."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from data_layer import CaseEvidence


@dataclass
class VariantMetrics:
    """Computed metrics and feasibility bounds for one (scope_id, ad_id) pair."""

    ad_variant_id: str
    scope_id: str
    eligible: bool
    spend_usd: float
    qualifying_outcomes: int | None
    primary: dict[str, Any]
    secondary: dict[str, Any]
    max_allocatable_usd: float
    ad_limit_remaining_capacity: int | None
    bookable: bool
    delivery_ids: list[str]


def _float_or_none(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _check_operator(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    raise ValueError(f"Unsupported secondary_operator: {operator}")


def compute_case_metrics(evidence: CaseEvidence) -> dict[tuple[str, str], VariantMetrics]:
    """Compute primary metrics, secondary limit checks, and spend bounds per (scope_id, ad_id)."""
    req = evidence.request
    objective = req["objective"]
    success_event = req["success_event"]
    budget_usd = float(req["budget_usd"])
    outcome_value_usd = _float_or_none(req.get("outcome_value_usd"))
    incentive_cost_usd = _float_or_none(req.get("incentive_cost_usd")) or 0.0
    secondary_metric = req["secondary_metric"]
    secondary_operator = req["secondary_operator"]
    secondary_limit_pct = float(req["secondary_limit_pct"])

    scope_by_id = {s["scope_id"]: s for s in evidence.client_scopes}
    ad_limit_by_pair = {
        (lim["scope_id"], lim["ad_id"]): lim for lim in evidence.ad_limits
    }

    grouped_deliveries: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in evidence.client_deliveries:
        grouped_deliveries[(d["scope_id"], d["ad_id"])].append(d)

    results: dict[tuple[str, str], VariantMetrics] = {}

    for (scope_id, ad_id), deliveries in sorted(grouped_deliveries.items()):
        scope = scope_by_id[scope_id]
        eligible = bool(scope["eligible"] == 1)
        total_spend = round(sum(float(d["spend_usd"]) for d in deliveries), 2)
        delivery_ids = [d["delivery_id"] for d in deliveries]

        # Primary outcome aggregation
        outcome_counts: list[int] = []
        outcome_pending = False
        outcome_missing = False
        for d in deliveries:
            rep = evidence.latest_outcome_reports.get((d["delivery_id"], success_event))
            if rep is None:
                outcome_missing = True
            elif rep["count"] is None:
                if rep["settles_on"] is not None:
                    outcome_pending = True
                else:
                    outcome_missing = True
            else:
                outcome_counts.append(int(rep["count"]))

        if outcome_pending:
            qualifying_outcomes = None
            p_status = "pending"
        elif outcome_missing:
            qualifying_outcomes = None
            p_status = "unavailable"
        else:
            qualifying_outcomes = sum(outcome_counts)
            p_status = "confirmed"

        # Primary metric computation
        if objective == "cost_per_outcome":
            p_unit = "USD"
            if p_status == "confirmed" and qualifying_outcomes is not None:
                if qualifying_outcomes > 0:
                    p_val: float | int | None = round(total_spend / qualifying_outcomes, 2)
                else:
                    p_val = None
                    p_status = "unavailable"
            else:
                p_val = None
        elif objective == "max_confirmed_outcomes":
            p_unit = "count"
            p_val = qualifying_outcomes if p_status == "confirmed" else None
        elif objective == "net_value":
            p_unit = "USD"
            if p_status == "confirmed" and qualifying_outcomes is not None:
                if outcome_value_usd is not None:
                    p_val = round(
                        qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - total_spend,
                        2,
                    )
                else:
                    p_val = None
                    p_status = "unavailable"
            else:
                p_val = None
        else:
            raise ValueError(f"Unsupported objective: {objective}")

        primary = {
            "name": objective,
            "unit": p_unit,
            "value": p_val,
            "status": p_status,
        }

        # Secondary metric aggregation
        sec_nums: list[int] = []
        sec_dens: list[int] = []
        sec_pending = False
        sec_missing = False
        for d in deliveries:
            srep = evidence.latest_secondary_reports.get((d["delivery_id"], secondary_metric))
            if srep is None:
                sec_missing = True
            elif srep["numerator"] is None:
                if srep["settles_on"] is not None:
                    sec_pending = True
                else:
                    sec_missing = True
            else:
                sec_nums.append(int(srep["numerator"]))
                sec_dens.append(int(srep["denominator"]))

        if sec_pending:
            s_status = "pending"
            s_val: float | None = None
            meets_limit: bool | None = None
        elif sec_missing or sum(sec_dens) == 0:
            s_status = "unavailable"
            s_val = None
            meets_limit = None
        else:
            raw_pct = 100.0 * sum(sec_nums) / sum(sec_dens)
            s_val = round(raw_pct, 2)
            s_status = "confirmed"
            meets_limit = _check_operator(raw_pct, secondary_operator, secondary_limit_pct)

        secondary = {
            "name": secondary_metric,
            "unit": "percent",
            "value": s_val,
            "status": s_status,
            "limit": secondary_limit_pct,
            "operator": secondary_operator,
            "meets_limit": meets_limit,
        }

        # Spend cap bounds
        if not eligible:
            max_alloc = 0.0
            rem_cap = None
        else:
            scope_cap = scope["max_spend_usd"] if scope["max_spend_usd"] is not None else budget_usd
            ad_lim = ad_limit_by_pair.get((scope_id, ad_id))
            ad_cap = (
                float(ad_lim["max_spend_usd"])
                if ad_lim is not None and ad_lim["max_spend_usd"] is not None
                else budget_usd
            )
            rem_cap = ad_lim["remaining_capacity"] if ad_lim is not None else None
            max_alloc = round(max(0.0, min(budget_usd, float(scope_cap), ad_cap)), 2)

        bookable = (
            eligible
            and max_alloc > 0
            and p_status == "confirmed"
            and s_status == "confirmed"
            and meets_limit is True
        )

        results[(scope_id, ad_id)] = VariantMetrics(
            ad_variant_id=ad_id,
            scope_id=scope_id,
            eligible=eligible,
            spend_usd=total_spend,
            qualifying_outcomes=qualifying_outcomes,
            primary=primary,
            secondary=secondary,
            max_allocatable_usd=max_alloc,
            ad_limit_remaining_capacity=rem_cap,
            bookable=bookable,
            delivery_ids=delivery_ids,
        )

    return results
