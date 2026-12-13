# Solution Design: Are the Campaigns Working?

## 1. Observed Rules & Constraints

From `problem_statement.md`, `dataset/output_json.md`, the SQLite schemas, and sample cases (`case_01`, `case_02`, `case_03`):

1. **Evidence Cutoff (`as_of`)**
   - Only records available on or before `as_of` (`reported_on <= as_of`, `effective_on <= as_of`) may be used for today's decision.
   - Reports with `count IS NULL` / `numerator IS NULL` and `settles_on > as_of` are `pending` (e.g., `case_01` Seattle text `secondary-report_04` settling `2026-06-08` after `as_of` `2026-06-05` and `decision_deadline` `2026-06-07`). Pending variants cannot be booked as confirmed winners.

2. **Scope & Eligibility (`case_scopes.sqlite`)**
   - Requests map `case_id` -> `case_scopes` -> `delivery_report` -> `ads`.
   - Only scopes with `eligible = 1` can receive budget. Deliveries from `eligible = 0` scopes must be excluded even if they share the same region/city name (e.g., `case_02` Chicago `scope_35` vs. `scope_40`).

3. **Budgets, Scope Caps, and Ad Limits (`ad_limits.sqlite`)**
   - Each eligible scope has `max_spend_usd` (`0.0` means the buy is closed, e.g., `case_03` Twin Cities `scope_115`).
   - `ad_limits` can impose tighter per-`(scope_id, ad_id)` `max_spend_usd` or `remaining_capacity` caps (e.g., `case_01` `ad-limit_01` capping `ad_12` in `scope_110` at `$55`).
   - Total rollout allocations must reconcile exactly: `sum(allocation_usd) + unallocated_budget_usd == budget_usd`.
   - Proposed future A/B test costs do **not** reduce `unallocated_budget_usd` (they are evaluated separately in `comparisons_json` when prices are given).

4. **Objectives & Secondary Limits**
   - Observed request objectives across the 500 scored requests: `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (with optional `outcome_value_usd` and `incentive_cost_usd`).
   - **`net_value` formula** (verified from `sample_output.csv` `case_12` and `case_26`/`outcome_value_usd` samples, plus `marketing_requests.csv` `case_59`):
     - `net_value = qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd` (with `incentive_cost_usd = 0` when omitted; when `outcome_value_usd` is omitted in CSV, per-ad contribution terms are specified in `question` or the campaign brief).
   - Secondary metric: `100 * numerator / denominator` compared against `secondary_limit_pct` using `secondary_operator` (`<=` or `>=`).
   - Variants failing the secondary limit (`meets_limit: false`) or with `pending` secondary status (`meets_limit: null`) are ineligible for confirmed rollout when a compliant confirmed alternative exists.

5. **Comparisons, Creatives, and Citations**
   - **Completed A/B tests (`ab_tests.sqlite`)**: Report `status: "analyzed"`, `comparison_id`, `arms`, `varied`, `held_fixed`, and `finding` covering both primary and secondary metrics per arm.
   - **Proposed A/B tests**: Report `status: "proposed"`, `comparison_id: null`, short arm names, `varied`, `held_fixed`, `decision_rule`, and budget/deadline feasibility fields when specified in the request.
   - **Creative recommendations**: Cite `ad_variant_id` (or `null` for a new creative), `element`, `proposed_change`, and exact `reference` (e.g., video timestamp `00:03–00:04` from `video_segment_metrics.sqlite`, image detail from `media/`, or copy line from `ads.sqlite`).
   - **Evidence refs**: Every key claim must cite a valid `source_id` (`case_XX`, `scope_XX`, `delivery_XX`, `outcome-report_XX`, `secondary-report_XX`, `ad-limit_XX`, `ab-test_XX`, `video-segment_XX`, etc.).

---

## 2. Proposed Agent Architecture

A three-layer pipeline separating deterministic data/math from LLM reasoning:

```text
[dataset/*] ──► (1) Python Data Layer ──► (2) Python Calculator & Checker ──► (3) LLM Judgment & Creative Step ──► (2b) Post-Check ──► output.csv
```

### Layer 1: Python Data Layer
- **Responsibility:** Read-only retrieval and `as_of` cutoff enforcement.
- **Functions:**
  - Load `marketing_requests.csv` (or `sample_marketing_requests.csv`) and match `campaign_id` to `dataset/campaign_briefs/*.md`.
  - Query `case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`, and `ads` for each `case_id`.
  - Filter all time-stamped records by `reported_on <= as_of` and `effective_on <= as_of`, resolving the latest report per `(delivery_id, event/metric)` and flagging `pending` reports (`settles_on > as_of` or null values).
  - Return a clean, structured JSON/dataclass bundle per case (including referenced `media_path`s when media inspection is needed).

### Layer 2: Python Calculator & Checker
- **Responsibility:** Deterministic metric computation, constraint bounds, and output verification.
- **Pre-LLM Calculator:**
  - Compute exact primary metrics (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) and secondary rates (`numerator / denominator * 100`, `meets_limit`, `status`).
  - Compute feasible allocation bounds per `(scope_id, ad_id)`: `eligible == 1`, `min(scope.max_spend_usd, ad_limit.max_spend_usd, remaining_budget)`.
  - Compute candidate test cost/deadline math when test parameters appear in the request.
- **Post-LLM Checker:**
  - Validate JSON array syntax for all `_json` columns against `dataset/output_json.md`.
  - Verify `sum(allocation_usd) + unallocated_budget_usd == budget_usd` and all `allocation_usd >= 0`.
  - Verify every funded `(scope_id, ad_variant_id)` is `eligible == 1`, within scope and ad limits, and does not violate a confirmed secondary limit.
  - Verify all cited `source_id`s exist in the case's retrieved evidence bundle.

### Layer 3: LLM Judgment & Creative Step (with Retry Loop & Media Cache)
- **Responsibility:** Contextual reasoning, creative/media analysis, A/B synthesis, and plan generation.
- **Inputs:** The cutoff-filtered case bundle + pre-computed metrics and feasible candidate bounds from Layers 1–2.
- **Creative Media Inspection & Caching:**
  - Whenever the `question` involves a creative (copy, image, video, opening shot, peer creative, etc.), inspect the actual image or video at `media_path` in `dataset/media/`.
  - Cache each media analysis result (keyed by `media_path` / file hash) so each asset is analyzed only once across the 500 requests.
- **Post-Check & Retry Loop (up to 2 retries):**
  - After the model produces a plan, run Layer 2's deterministic Post-Check.
  - If any error is found (e.g., budget mismatch, cap/eligibility violation, invalid JSON, or unknown `source_id`), send the exact error list back to the model and retry, up to **2 retries** per case.
- **Tasks:**
  - Interpret nuanced `question` requirements (e.g., why a pending ad cannot change today's booking, why a city name alone is misleading, or how to rank placements).
  - Select final allocations within the verified feasible candidates.
  - Author `creative_recommendations_json`, `comparisons_json` (both `analyzed` and `proposed`), `evidence_refs_json`, and concise `rationale`.
  - Log per-call model name, input/output tokens, and estimated cost for `evaluation/usage_report.md`.
