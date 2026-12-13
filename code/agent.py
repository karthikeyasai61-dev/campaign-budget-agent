"""Layer 3 LLM agent with compact prompts, simple-case solver, media cache, and model fallback."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from calculator import VariantMetrics, compute_case_metrics
from checker import JSON_ARRAY_COLUMNS, validate_output_row
from data_layer import CaseEvidence
from media_inspector import MediaInspector, needs_media_inspection
from retry_utils import call_with_backoff

COMPLEX_QUESTION_RE = re.compile(
    r"\b(test|a/b|propose|compar|video|image|photo|poster|opening|scene|shot|timestamp|"
    r"creative|new ad|signed contribution|reservation|bundle|package|peer|competitor)\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are a senior marketing analytics strategist.
Given a client request, brief summary, scope/metric summaries, and optional media/AB-test details, output ONLY a single JSON object:
{
  "allocations_json": [{"ad_variant_id": "...", "scope": {"scope_id": "..."}, "allocation_usd": 0}],
  "unallocated_budget_usd": 0,
  "decision_metrics_json": [...],
  "creative_recommendations_json": [...],
  "comparisons_json": [...],
  "evidence_refs_json": [{"source_id": "...", "detail": "..."}],
  "rationale": "..."
}

Rules:
1. Only allocate to eligible scopes (eligible == true) and campaign ads, with allocation_usd > 0 (never emit $0 rows).
2. Respect scope.max_spend_usd, ad_limits, and budget_usd. sum(allocation_usd) + unallocated_budget_usd MUST equal budget_usd.
3. Do NOT allocate where secondary.meets_limit is false, or pending before decision_deadline when a confirmed compliant option exists.
4. Proposed test costs do NOT reduce unallocated_budget_usd. Only include objects in comparisons_json if there is an actual analyzed ("status":"analyzed") or proposed ("status":"proposed") comparison; otherwise use [].
5. Every source_id in evidence_refs_json MUST be in valid_source_ids."""


class CampaignAgent:
    """Multi-provider fallback agent (Groq -> Gemini Flash-Lite -> Gemini Flash) with token optimization."""

    FALLBACK_CHAIN: tuple[tuple[str, str], ...] = (
        ("groq", "openai/gpt-oss-120b"),
        ("gemini", "gemini-2.5-flash-lite"),
        ("gemini", "gemini-2.5-flash"),
    )

    def __init__(
        self,
        dataset_dir: str | Path,
        cache_dir: str | Path | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
        max_retries: int = 2,
    ) -> None:
        try:
            from dotenv import load_dotenv

            load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        except ImportError:
            pass

        self.dataset_dir = Path(dataset_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(__file__).parent / ".cache"
        self.max_retries = max_retries
        self.gemini_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.groq_key = os.environ.get("GROQ_API_KEY")

        self.gemini_client = None
        if self.gemini_key:
            from google import genai

            self.gemini_client = genai.Client(api_key=self.gemini_key)

        self.groq_client = None
        if self.groq_key:
            from groq import Groq

            self.groq_client = Groq(api_key=self.groq_key)

        self._active_chain = self._build_chain(model_name)
        if not self._active_chain:
            raise RuntimeError("No API keys configured (need GROQ_API_KEY and/or GEMINI_API_KEY).")

        self._chain_idx = 0
        self.model_name = self._active_chain[0][1]
        self.media_inspector = MediaInspector(
            dataset_dir=self.dataset_dir,
            cache_path=self.cache_dir / "media_cache.json",
            model_name="gemini-2.5-flash",
        )
        self.usage_totals: dict[str, int] = {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        self.usage_by_model: dict[str, dict[str, int]] = defaultdict(
            lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        )
        self.last_case_meta: dict[str, Any] = {
            "used_fallback": False,
            "fallback_reason": None,
            "models_used": [],
        }

    def _build_chain(self, explicit_model: str | None) -> list[tuple[str, str]]:
        chain: list[tuple[str, str]] = []
        if explicit_model:
            prov = "groq" if ("gpt-oss" in explicit_model or "llama" in explicit_model) else "gemini"
            chain.append((prov, explicit_model))
        for prov, mname in self.FALLBACK_CHAIN:
            if prov == "groq" and not self.groq_client:
                continue
            if prov == "gemini" and not self.gemini_client:
                continue
            if (prov, mname) not in chain:
                chain.append((prov, mname))
        return chain

    def _record_usage(self, model_name: str, in_tok: int, out_tok: int) -> None:
        self.usage_totals["calls"] += 1
        self.usage_totals["input_tokens"] += in_tok
        self.usage_totals["output_tokens"] += out_tok
        self.usage_by_model[model_name]["calls"] += 1
        self.usage_by_model[model_name]["input_tokens"] += in_tok
        self.usage_by_model[model_name]["output_tokens"] += out_tok

    def _call_provider(self, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], str]:
        """Call the active model, switching automatically down the fallback chain on quota/rate errors."""
        last_exc: Exception | None = None
        while self._chain_idx < len(self._active_chain):
            prov, mname = self._active_chain[self._chain_idx]
            self.model_name = mname
            try:
                if prov == "groq":
                    resp = call_with_backoff(
                        lambda: self.groq_client.chat.completions.create(
                            model=mname,
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            temperature=0.0,
                            response_format={"type": "json_object"},
                        ),
                        max_attempts=5,
                    )
                    u = resp.usage
                    self._record_usage(mname, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)
                    return json.loads(resp.choices[0].message.content), mname

                from google.genai import types

                resp = call_with_backoff(
                    lambda: self.gemini_client.models.generate_content(
                        model=mname,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=0.0,
                            response_mime_type="application/json",
                        ),
                    ),
                    max_attempts=3,
                )
                u = getattr(resp, "usage_metadata", None)
                if u is not None:
                    self._record_usage(
                        mname,
                        getattr(u, "prompt_token_count", 0) or 0,
                        getattr(u, "candidates_token_count", 0) or 0,
                    )
                return json.loads(resp.text), mname
            except Exception as exc:
                last_exc = exc
                msg = str(exc).upper()
                if any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "QUOTA", "RATE_LIMIT", "503", "UNAVAILABLE", "404", "NOT_FOUND")):
                    self._chain_idx += 1
                    continue
                raise
        raise RuntimeError(f"All fallback models exhausted. Last error: {last_exc}")

    def _deterministic_fallback(
        self,
        evidence: CaseEvidence,
        computed_metrics: dict[tuple[str, str], VariantMetrics],
        reason: str,
    ) -> dict[str, Any]:
        """Deterministic fallback used only if the model fails retries or all models hit quota."""
        req = evidence.request
        budget = float(req["budget_usd"])
        obj = req["objective"]

        bookable = [vm for vm in computed_metrics.values() if vm.bookable]
        if obj == "cost_per_outcome":
            bookable.sort(key=lambda v: (float(v.primary["value"]), -v.max_allocatable_usd))
        else:
            bookable.sort(key=lambda v: (-float(v.primary["value"]), -v.max_allocatable_usd))

        scope_used: dict[str, float] = defaultdict(float)
        scope_caps = {
            s["scope_id"]: (float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else budget)
            for s in evidence.client_scopes
            if s["eligible"] == 1
        }
        remaining = budget
        allocs: list[dict[str, Any]] = []
        used_scopes: set[str] = set()

        for vm in bookable:
            if remaining <= 1e-6:
                break
            if vm.scope_id in used_scopes:
                continue
            sc_rem = scope_caps.get(vm.scope_id, 0.0) - scope_used[vm.scope_id]
            amt = round(min(remaining, sc_rem, vm.max_allocatable_usd), 2)
            if amt > 0:
                amt_val: int | float = int(amt) if amt.is_integer() else amt
                allocs.append(
                    {
                        "ad_variant_id": vm.ad_variant_id,
                        "scope": {"scope_id": vm.scope_id},
                        "allocation_usd": amt_val,
                    }
                )
                remaining = round(remaining - amt, 2)
                scope_used[vm.scope_id] += amt
                used_scopes.add(vm.scope_id)

        unalloc_val: int | float = int(remaining) if remaining.is_integer() else remaining

        dm_list = [
            {
                "ad_variant_id": vm.ad_variant_id,
                "scope": {"scope_id": vm.scope_id},
                "spend_usd": vm.spend_usd,
                "qualifying_outcomes": vm.qualifying_outcomes,
                "primary": vm.primary,
                "secondary": vm.secondary,
            }
            for vm in computed_metrics.values()
            if vm.eligible
        ]

        refs: list[dict[str, str]] = [
            {"source_id": req["case_id"], "detail": f"Budget ${budget:g}, objective {obj}, limit {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%"}
        ]
        for s in evidence.client_scopes:
            refs.append({"source_id": s["scope_id"], "detail": f"{s['region']} ({'eligible' if s['eligible'] == 1 else 'ineligible'}, cap={s['max_spend_usd']})"})
        for a in allocs:
            vm = computed_metrics[(a["scope"]["scope_id"], a["ad_variant_id"])]
            for did in vm.delivery_ids:
                refs.append({"source_id": did, "detail": f"Delivery for {vm.ad_variant_id} in {vm.scope_id}"})

        alloc_summary = ", ".join(
            f"${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}" for a in allocs
        ) or "no eligible compliant placements"
        rationale_text = (
            f"Allocated {alloc_summary} (unallocated ${unalloc_val}) based on {obj} "
            f"within scope/ad limits and {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%."
        )

        print(f"  [FALLBACK] {req['case_id']}: {reason}", flush=True)
        return {
            "case_id": req["case_id"],
            "allocations_json": json.dumps(allocs, ensure_ascii=False),
            "unallocated_budget_usd": unalloc_val,
            "decision_metrics_json": json.dumps(dm_list, ensure_ascii=False),
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps(refs, ensure_ascii=False),
            "rationale": rationale_text,
        }

    def _build_compact_prompt(
        self,
        evidence: CaseEvidence,
        computed_metrics: dict[tuple[str, str], VariantMetrics],
        media_notes: list[dict[str, Any]],
    ) -> str:
        active_ads = {d["ad_id"] for d in evidence.client_deliveries}
        ad_map = {
            a["ad_id"]: {"ad_copy": a["ad_copy"], "cta": a["cta"], "ad_source": a["ad_source"]}
            for a in evidence.ads
            if a["ad_id"] in active_ads or a["ad_source"] == "campaign"
        }
        payload: dict[str, Any] = {
            "request": evidence.request,
            "brief_excerpt": evidence.campaign_brief_text[:600],
            "eligible_scopes": [
                {k: s[k] for k in ("scope_id", "region", "audience", "platform", "channel", "max_spend_usd")}
                for s in evidence.client_scopes
                if s["eligible"] == 1
            ],
            "ineligible_scope_ids": [s["scope_id"] for s in evidence.client_scopes if s["eligible"] != 1],
            "ad_limits": evidence.ad_limits,
            "variant_metrics": [asdict(vm) for vm in computed_metrics.values()],
            "ads": ad_map,
            "valid_source_ids": sorted(evidence.valid_source_ids),
        }
        if evidence.ab_tests:
            payload["ab_tests"] = evidence.ab_tests
        if evidence.video_segment_metrics:
            payload["video_segment_metrics"] = evidence.video_segment_metrics
        if media_notes:
            payload["media_inspection_notes"] = media_notes
        if evidence.peer_deliveries and re.search(r"\b(peer|competitor|similar)\b", evidence.request["question"], re.I):
            payload["peer_deliveries"] = evidence.peer_deliveries[:5]
        return json.dumps(payload, ensure_ascii=False)

    def solve_case(self, evidence: CaseEvidence) -> tuple[dict[str, Any], list[str], int]:
        """Have the model decide allocations; use deterministic solver only as fallback."""
        computed_metrics = compute_case_metrics(evidence)
        self.last_case_meta = {"used_fallback": False, "fallback_reason": None, "models_used": []}

        media_notes: list[dict[str, Any]] = []
        if self.gemini_client and needs_media_inspection(evidence.request["question"], evidence.video_segment_metrics):
            active_ad_ids = {d["ad_id"] for d in evidence.client_deliveries + evidence.peer_deliveries}
            seen_paths: set[str] = set()
            for ad in evidence.ads:
                if active_ad_ids and ad["ad_id"] not in active_ad_ids:
                    continue
                mpath = ad.get("media_path") or ""
                if mpath and mpath not in seen_paths:
                    seen_paths.add(mpath)
                    try:
                        note = self.media_inspector.inspect_asset(
                            self.gemini_client, mpath, self.usage_totals
                        )
                        if note:
                            media_notes.append({"ad_id": ad["ad_id"], **note})
                    except Exception:
                        pass

        base_prompt = self._build_compact_prompt(evidence, computed_metrics, media_notes)
        prompt_parts = [base_prompt]
        last_errors: list[str] = []
        row: dict[str, Any] = {}

        for attempt in range(self.max_retries + 1):
            try:
                raw, used_model = self._call_provider(SYSTEM_PROMPT, "\n\n".join(prompt_parts))
                self.last_case_meta["models_used"].append(used_model)
            except json.JSONDecodeError as exc:
                last_errors = [f"Invalid JSON output: {exc}"]
                prompt_parts.append(
                    f"Previous response was invalid JSON ({exc}). Return ONLY valid JSON."
                )
                continue
            except Exception as exc:
                reason = f"Model provider failure: {type(exc).__name__}: {exc}"
                fb_row = self._deterministic_fallback(evidence, computed_metrics, reason)
                fb_errs = validate_output_row(fb_row, evidence, computed_metrics)
                self.last_case_meta["used_fallback"] = True
                self.last_case_meta["fallback_reason"] = reason
                return fb_row, fb_errs, attempt

            row = {
                "case_id": evidence.request["case_id"],
                "unallocated_budget_usd": raw.get("unallocated_budget_usd", 0),
                "rationale": raw.get("rationale", ""),
            }
            for col in JSON_ARRAY_COLUMNS:
                val = raw.get(col, [])
                row[col] = json.dumps(val, ensure_ascii=False) if not isinstance(val, str) else val

            last_errors = validate_output_row(row, evidence, computed_metrics)
            if not last_errors:
                return row, [], attempt

            prompt_parts.append(
                "Previous JSON failed validation:\n"
                + "\n".join(f"- {e}" for e in last_errors)
                + "\nFix every error and return the corrected JSON object."
            )

        reason = f"Exceeded {self.max_retries} retries with validation errors: {last_errors}"
        fb_row = self._deterministic_fallback(evidence, computed_metrics, reason)
        fb_errs = validate_output_row(fb_row, evidence, computed_metrics)
        self.last_case_meta["used_fallback"] = True
        self.last_case_meta["fallback_reason"] = reason
        return fb_row, fb_errs, self.max_retries
