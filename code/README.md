# Campaign Allocation Agent & Evaluator

## Setup

```bash
pip install -r code/requirements.txt
cp code/.env.example .env
# Add GROQ_API_KEY and/or GEMINI_API_KEY to .env
```

## Reproduce `output.csv` and Evaluation Reports

From the repository root:

```bash
python code/main.py --delay 1.0
python code/evaluation/main.py
```

To resume an interrupted run or re-run only deterministic/fallback cases:

```bash
python code/main.py --resume --delay 1.0
python code/main.py --only-fallback --delay 1.0
```

## Architecture & Comparisons

1. **Data Layer (`data_layer.py`):** Queries all 8 SQLite databases read-only, matches `campaign_id` to `dataset/campaign_briefs/*.md`, and enforces `as_of` cutoffs on `delivery_date`, `reported_on`, and `effective_on`. Includes peer ads (`ad_source = 'peer'`) and their scopes.
2. **Calculator & Checker (`calculator.py`, `checker.py`):** Deterministically computes primary metrics (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`), secondary rates and limit checks (`<=` / `>=`), and feasible `(scope_id, ad_id)` spend bounds. Validates JSON schema, budget reconciliation, eligibility, caps, secondary limits, and `source_id` citations.
3. **Agent & Media Cache (`agent.py`, `media_inspector.py`, `retry_utils.py`):** Sends filtered evidence, precomputed metrics, and feasible bounds to the fallback model chain (`openai/gpt-oss-120b` via Groq → `gemini-2.5-flash-lite` → `gemini-2.5-flash`), inspects images/videos once per asset (`media_cache.json`) when visual/video cues apply, and retries up to 2 times on checker/JSON errors. Uses the deterministic solver only as a logged fallback if retries/quotas are exhausted.
4. **Evaluator (`evaluation/main.py`):** Runs `validate_output_row`, checks `decision_metrics_json` against `compute_case_metrics`, compares against `sample_output.csv` when available, and writes `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Reproducibility & Nondeterminism

- All LLM calls use `temperature=0.0`, though minor provider-side nondeterminism and rate-limit fallback switching between Groq (`openai/gpt-oss-120b`) and Gemini (`gemini-2.5-flash`) can affect exact wording and token counts.
- Estimated cost for the 500-request run is ~$0.34 USD (`evaluation/usage_report.md`).
