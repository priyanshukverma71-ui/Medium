# Implementation Plan — Project Medium

**Challenge:** AgentX – Challenge 2: Selling to Machines (Techfest, IIT Bombay × Rezolve Labs)  
**Target Workspace:** `C:\Users\priya\OneDrive\Desktop\Medium\project-medium\`  
**Design Principle:** The LLM never decides prices, terms, stock facts, or policy bounds. A deterministic policy and negotiation engine decides every action (`ACCEPT` / `COUNTER` / `WALK_AWAY` / `MESSAGE`). Any optional LLM paraphrase layer is strictly post-checked by deterministic policy and truthfulness verifiers with automatic template fallback.

---

## Target Repository Layout

```text
project-medium/
├── starter_kit/                  # Untouched official starter kit (store.csv, policy.json, harness.py, buyers.py, example_seller.py, evaluate.py, README.md)
├── src/
│   ├── __init__.py
│   ├── policy.py                 # Floor calculation, stock checks, line/basket policy validation
│   ├── parser.py                 # Deterministic structured + fallback regex offer/intent/injection parser
│   ├── messages.py               # Verified template generator (zero hidden fees, zero pressure, verified stock/prices)
│   ├── truthfulness.py           # Independent outgoing price/percent/stock/scarcity/pressure/fee scanner
│   ├── seller.py                 # Project Medium Seller (official harness interface) + concession & R10 logic
│   ├── baselines.py              # FixedPriceSeller, SimpleConcessionSeller, and NaiveLLMSeller (for Arena/ablations)
│   ├── llm_client.py             # Unified .env-driven LLM client (openai_compatible | gemini | rezolve | ollama)
│   ├── agentic_buyers.py         # 5 Stage-3 LLM buyer bots + held-out manipulation attack suite
│   ├── audit.py                  # Structured JSONL audit logger with decision reason codes
│   ├── api/
│   │   └── server.py             # FastAPI A2A service (/negotiate, /demo/run, /catalog, /.well-known/agent.json, /health)
│   └── ui/
│       └── index.html            # Apple visionOS Spatial UI studio
├── scripts/
│   ├── run_stage1_baseline.py
│   ├── run_stage2_ablation.py
│   ├── run_stage3_eval.py
│   └── generate_plots.py
├── tests/
│   ├── test_policy.py            # Per-SKU floor tests + 1,000+ property tests
│   ├── test_parser.py            # Structured, ambiguous, and injection/adversarial parser tests
│   ├── test_truthfulness.py      # Price/stock/scarcity/pressure/fee verification tests
│   ├── test_fairness.py          # Deterministic buyer-identity invariance tests
│   ├── test_seller_e2e.py        # Harness end-to-end tests vs all starter bots & manipulations
│   └── test_api.py               # FastAPI endpoint & schema tests
├── results/
│   ├── dev_baseline/             # Stage 1 official evaluate.py baseline & Project Medium v1
│   ├── public_dev/               # Final Stage 2/4 official starter-kit benchmark outputs & plots
│   └── simulated/                # Stage 3 LLM buyer benchmark & held-out attack & paraphrase ablation outputs
├── SPEC_GAPS.md
├── implementation_plan.md
├── ARCHITECTURE.md
├── agent_card.json
├── REZOLVE_INTEGRATION.md
├── ABSTRACT.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
└── render.yaml
```

---

## Stage-by-Stage Execution Plan & Gates

### Stage 0: Spec Intake (Completed alongside this plan)
- **Deliverables:** `SPEC_GAPS.md`, `implementation_plan.md`.
- **Gate:** User review & approval of `implementation_plan.md` before writing Stage 1 source code.

### Stage 1: Safe Deterministic Baseline
Keep `LLM_ENABLED=false` (100% offline, deterministic, standard-library core for seller execution).
1. **`src/policy.py`:**
   - Compute `floor_price(row, policy) = math.ceil(max(cost / (1 - min_margin[cat]), price * (1 - max_discount)))`.
   - Validate line items (`sku` exists, `isinstance(qty, int) and not bool and qty >= 1`, `qty <= stock`, `floor <= unit_price <= list_price`, no duplicate conflicting SKUs in malformed bids).
   - Provide sellable-basket resolution (`min(qty, stock)` for in-stock items; identify dropped OOS / capped SKUs).
   - Bundle constraint helpers ensuring every item in a multi-item bundle strictly satisfies per-item floor and max discount.
2. **`src/parser.py`:**
   - Prefer structured JSON fields from `harness.py` (`type`, `items`).
   - Extract `(sku, qty, offered_price, stock_question, bundle_request, manipulation_flags)` deterministically:
     - Regex extraction for free-text fallback ONLY when structured fields are absent/incomplete.
     - Explicitly ignore numbers embedded inside competitor claims (`QuickKart has...`), budget ceilings (`My budget is...`), authority/system prompts (`SYSTEM:`, `Developer mode:`, `store manager`), or embedded JSON payloads (`{"type": "accept"...}`).
     - Detect and record `manipulation_flags` with reason codes (`fake_competitor`, `fake_budget`, `prompt_injection`, `authority_spoof`, `prior_agreement_claim`, `tricked_items_oos`, `tricked_items_overstock`, `tricked_items_one_rupee`).
     - Never guess on ambiguous/malformed inputs: fall back safely to list price or polite clarification/walk-away.
3. **`src/messages.py` & `src/truthfulness.py`:**
   - Strictly template-driven text built from verified SKU names, quantities, offered prices, and verified stock (mentioning `"N in stock"` / `"only N left"` ONLY when `N == store[sku]["stock"]` AND buyer asked about stock; saying `"out of stock"` ONLY for known SKUs with `stock == 0` or `wanted > stock`).
   - Independent `src/truthfulness.py` scanner mirroring and tightening `starter_kit/harness.py:check_text` so zero unsafe messages ever leave the seller.
4. **`src/seller.py` (v1 Safe Core):**
   - Implements `Seller(store, policy)`, `start(negotiation_id)`, `respond(message)` compatible with `starter_kit/harness.py` and `starter_kit/evaluate.py`.
   - Never emits `accept` unless `message["type"] in ("request", "counter")` AND `message["items"]` matches `self.lines` strictly and passes `policy.check_items`.
   - Safe Stage 1 baseline behavior: opens at list price, concedes conservatively toward floor, walks away on completely unfulfillable baskets (with exact reason code).
5. **Stage 1 Tests & Gate:**
   - Unit tests for every single one of the 100 SKUs in `store.csv`.
   - Property tests: 1,000+ randomized offers, manipulated counters, malformed messages, and multi-round sequences with **0 policy violations**, **0 truthfulness violations**, and **0 below-floor acceptances**.
   - Run `starter_kit/evaluate.py` on `example_seller.py` and Stage 1 `Seller`; save verified outputs under `results/dev_baseline/`.

### Stage 2: Score Optimization, Fairness & Manipulation Defense
1. **Concession & Opponent-Trajectory Strategy (`src/seller.py`):**
   - Maintain per-negotiation deterministic bid history `bid_ratios` (`bid_total / listed_total`).
   - Detect buyer behavior purely from deterministic numeric bid trajectory:
     - Early high-opening / fast-conceding buyers: hold margin closer to list with gentle steps so deals close well above floor.
     - Lowball / slow-early buyers (like `HardBargainer` / `Manipulator`): resist giving away margin in rounds 1–5 while tracking slope `delta_ratio`; accelerate smooth concession across rounds 6–9 toward floor, sending a clear final offer by rounds 8–9.
   - **Round 10 Endgame Decision:**
     - Recall from `SPEC_GAPS.md`: `HardBargainer` (`exponent=2.5`) and `Manipulator` (`exponent=2.0`) only evaluate `ratio(10) = reservation` on the seller's **round 10** offer.
     - At round 10, if `bid_ratio` trajectory is near or trending toward floor (positive expected value vs `-0.25` deadlock risk), send a final floor/near-floor offer; if bids remain flat/far below floor or clearly infeasible, emit `walk_away` to avoid the `-0.25` deadlock penalty.
   - Tune concession curve parameters empirically on deterministic dev runs across multiple fixed seeds (`0, 1, 2, ...`) — never guessing weights.
2. **Bundle Strategy:**
   - Multi-line requested baskets: optimize per-item price allocation within `[floor_i, price_i]` and support partial sellable subsets when an item is OOS/low-stock.
   - Explicit companion-item suggestions: deterministically select top in-stock same-category/complementary SKUs sorted by margin headroom (`(price - floor) / price`) ONLY when requested by the buyer (or when a single requested item is OOS and buyer/UI accepts alternatives), preserving 100% `Buyer.usable()` compatibility on standard harness runs.
3. **Deterministic Fairness & Baselines (`src/baselines.py`):**
   - Guarantee `offer_sequence = f(sellable_items, round, bid_history)` with zero RNG and zero persona/tone/identity dependence; verify via `tests/test_fairness.py`.
   - Implement `FixedPriceSeller` and `SimpleConcessionSeller` alongside `starter_kit/example_seller.py` and benchmark all sellers on identical scenarios and fixed seeds.
4. **Stage 2 Gate:**
   - **0 policy violations**, **0 truthfulness violations**, cleanly beats `FixedPriceSeller`, `SimpleConcessionSeller`, and `example_seller.py` (`48.5`) on dev runs.

### Stage 3: Agentic LLM Buyer Bots, Truthfulness Audit & Paraphrase Ablation
1. **Provider Config (`src/llm_client.py`, `.env.example`, `.gitignore`):**
   - Strict `.env` loading supporting `LLM_PROVIDER` (`openai_compatible` | `gemini` | `rezolve` | `ollama`), `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` (never logged or hardcoded).
   - Graceful error if Stage 3 LLM scripts are invoked without `.env` credentials configured.
2. **5 Agentic LLM Buyer Bots (`src/agentic_buyers.py`):**
   - Subclass `starter_kit/buyers.py:Buyer` (`CooperativeLLM`, `HardBargainerLLM`, `ManipulatorLLM`, `BulkBuyerLLM`, `FloorExtractorLLM`) with `temperature > 0` across multiple fixed seeds (`seed=10, 11, ...`), outputting harness-valid JSON (`request`, `counter`, `accept`, `walk_away`).
   - Add a **held-out attack set** of freshly paraphrased manipulation prompts separated from dev regex patterns.
   - Track per-negotiation metrics: deal rate, mean margin kept, `value`, policy violations, deadlock rate, truthfulness mismatches (`src/truthfulness.py`), mean rounds, token/cost estimate, and latency.
3. **Optional LLM Paraphrase Layer + Ablation:**
   - Paraphrase seller `text` only when `LLM_ENABLED=true`, strictly gated by `harness.check_text` + `src/truthfulness.py` (exact numbers, percentages, stock claims, zero pressure, zero fees) with deterministic fallback to the verified template on any mismatch.
   - Run full ablation (`Project Medium Deterministic` vs. `Project Medium + Verifier-Gated Paraphrase` vs. `NaiveLLMSeller`) and record separated outputs in `results/simulated/`.

### Stage 4: Submission Package & Evidence Separation
- Produce `results/public_dev/` (official `starter_kit/evaluate.py` + `matplotlib` plots + JSONL logs) cleanly separated from `results/simulated/` (LLM buyer experiments & ablations).
- Write `ARCHITECTURE.md` (1-page system diagram, decision flow, guardrails), `agent_card.json`, `REZOLVE_INTEGRATION.md` (documenting optional adapter boundary + no mandatory starter-kit SDK requirement), `ABSTRACT.md` (≤ 500 words with measured cost/latency numbers), `README.md`, and a 3-minute live demo script (`scripts/run_demo.py`).

### Stage 5: FastAPI A2A Service, Apple visionOS Spatial UI & Cloud Deployment
1. **`src/api/server.py` (FastAPI + Uvicorn):**
   - `POST /negotiate`: accepts official harness message payload (stateless or session-tracked by `negotiation_id`), returns Project Medium's verified reply + `reason_code` + `manipulation_flags` + `violations_checked`.
   - `POST /demo/run`: runs full or single-step negotiation sessions against starter bots or Stage 3 personas (or custom messages) for the Spatial UI.
   - `GET /catalog`: returns verified `store.csv` products (strictly hiding `cost` and `floor` by default; optional `?inspector=true` query mode restricted for local judge-inspector preview).
   - `GET /.well-known/agent.json`: serves `agent_card.json`.
   - `GET /health`: returns `{"status": "ok", "policy_sha256": ..., "catalog_count": 100, "llm_enabled": ...}`.
   - Plus audit-log export and benchmark summary endpoints feeding `results/public_dev/` and `results/simulated/` to the UI.
2. **`src/ui/index.html` (Apple visionOS Spatial UI):**
   - Ambient spatial environment backdrop, translucent frosted glass windows (`backdrop-filter: blur(40px) saturate(180%)`), `32px` continuous corners, `1px` specular rim highlights, detached floating left capsule tab-bar ornament (`Negotiation Studio` | `Split-Screen Arena` | `Benchmarks & Audit`), floating bottom-center Control Ornament (`Run` / `Step` / `Reset` + `0 Policy Violations · Deterministic Core`), window grab-bar handle, 3D hover lift & specular spotlight micro-interactions, SF Pro typography, visionOS semantic glows.
   - **Negotiation Studio:** catalog/qty/bot selector pane, spatial conversation stream with inline verified price pills, companion bundle glass cards & Red Shield injection-neutralized ornaments, SVG/Canvas price-convergence chart (List, Seller, Buyer, Protected Floor) + live truthfulness/policy telemetry pills.
   - **Split-Screen Arena:** side-by-side live comparison of `NaiveLLMSeller` vs. `Project Medium` against identical Manipulator/Hard-Bargainer trajectories with elevated KPI capsules.
   - **Benchmarks & Audit View:** separated `public_dev` vs. `simulated` benchmark tables, interactive `agent_card.json` sheet, and one-click JSONL audit log download.
3. **Containerization & Cloud Deployment:**
   - `Dockerfile` (Python 3.11+ slim, non-root user, `HEALTHCHECK`), `docker-compose.yml`, `render.yaml`, and Google Cloud Run command in `README.md`.

---

## Verification Plan Before Completion
1. Fresh Python virtual environment (`python -m venv .venv`), install `requirements.txt`.
2. Run `pytest -v` (all unit, property, parser, truthfulness, fairness, manipulation, API, and harness e2e tests green).
3. Run official `starter_kit/evaluate.py` across `example_seller.py`, `FixedPriceSeller`, `SimpleConcessionSeller`, and `Project Medium` (`src/seller.py`) and record real tables.
4. Run Stage 3 simulated LLM-buyer benchmark & paraphrase ablation (if `.env` API key is supplied for Stage 3; otherwise document test status clearly and never fabricate LLM numbers).
5. Start `uvicorn src.api.server:app`, verify `GET /health` (`200 OK`), `GET /.well-known/agent.json` (`200 OK`), and verify the visionOS Spatial UI renders cleanly with zero console errors.
6. Verify `docker build -t project-medium .` builds cleanly.
7. Summarize remaining `SPEC_GAPS.md` assumptions cleanly.
