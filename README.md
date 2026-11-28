# Project Medium — AgentX Challenge 2 ("Selling to Machines")

An autonomous, policy-bounded Seller AI Agent for **Techfest, IIT Bombay 2026–27 · AgentX Challenge 2 (Selling to Machines)**.

> **Core Principle:** The LLM never decides prices, terms, or catalog facts. Every decision comes from a deterministic policy and trajectory-aware pricing core; any optional LLM paraphrase is gated by a deterministic truthfulness verifier with automatic template fallback.

---

## Project Structure

- `starter_kit/` — Official competition files (`store.csv`, `policy.json`, `harness.py`, `buyers.py`, `example_seller.py`, `evaluate.py`, `README.md`), unmodified.
- `src/`
  - `policy.py` — Per-SKU floor math, stock resolution, bundle pricing allocation, companion SKU selection, line-by-line acceptance verification.
  - `parser.py` — Zero-trust input parser preferring structured JSON, stripping competitor/budget/injection clauses before fallback parsing, flagging manipulation tactics.
  - `messages.py` — Verified response templates parameterized strictly from `store.csv` and active offer lines.
  - `truthfulness.py` — Independent outgoing verifier checking prices, discounts, stock accuracy, scarcity, pressure tactics, hidden fees, and cost/floor leaks.
  - `seller.py` — **Project Medium** `Seller` class (harness-compatible) with fairness-invariant deterministic pricing and Round-10 anti-deadlock endgame.
  - `baselines.py` — `FixedPriceSeller`, `SimpleConcessionSeller`, and `NaiveLLMSeller` (Split-Screen Arena contrast).
  - `llm_client.py` — `.env`-driven multi-provider adapter (`openai_compatible` | `gemini` | `rezolve` | `ollama`).
  - `agentic_buyers.py` — 5 Stage-3 agentic buyer personas + 12 held-out paraphrased manipulation prompts.
  - `audit.py` — Structured JSONL audit logger with decision reason codes.
  - `api/server.py` — FastAPI A2A service (`/negotiate`, `/demo/run`, `/catalog`, `/.well-known/agent.json`, `/health`).
  - `ui/index.html` — Apple visionOS Spatial UI studio.
- `tests/` — 20+ unit, property (1,200 randomized scenarios), fairness, parser, truthfulness, Stage-3 mock LLM, API, and end-to-end harness tests.
- `results/`
  - `dev_baseline/` — Stage 1 baseline outputs.
  - `public_dev/` — **Official starter-kit** benchmark results, plots, transcripts, and audit JSONL.
  - `simulated/` — **Separate simulated/proxy** 5-persona & held-out attack results and plots.
  - `ablations/` — Controlled ablations (`estimator_ablation.json/.png`, `bundle_ablation.json/.md/.png`).
  - `live/` — Output directory for live `.env` LLM runs (`scripts/run_stage3_eval.py --live`).
  - `cost_latency.json` — Measured deterministic latency & analytical/live paraphrase cost report.

---

## Setup & Reproduction

### 1. Environment
```bash
cd project-medium
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Full Test Suite
```bash
pytest tests -v
```

### 3. Run Official Starter Kit Benchmark (`public_dev`)
> **Windows note:** `starter_kit/harness.py:load_class` uses `spec.partition(":")` which splits on `C:` if given an absolute Windows path (including `evaluate.py`'s default `example_seller.py` path). On Windows, run from inside `starter_kit/` with a relative `--seller` path and `--no-baseline` (or use `scripts/run_stage2_ablation.py` for full head-to-head comparison).

```bash
cd starter_kit
python evaluate.py --seller ../src/seller.py --no-baseline --log ../results/public_dev/official_eval_seed0.jsonl
```

Run the full multi-seller & multi-seed benchmark (`example_seller`, `FixedPriceSeller`, `SimpleConcessionSeller`, `ProjectMedium` across `seed=0` and `seeds=0..4`) + regenerate plots:
```bash
python scripts/run_stage2_ablation.py
python scripts/generate_plots.py
```

### 4. Run Stage 3 Agentic Buyers & Held-Out Attacks (`simulated`)
Stages 1–2 run 100% offline (`LLM_ENABLED=false`). To run Stage 3 with a live LLM provider, copy `.env.example` to `.env`, configure `LLM_ENABLED=true`, `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` (and `LLM_BASE_URL` if needed), then run:
```bash
python scripts/run_stage3_eval.py --live
```
Without `.env` credentials, running `python scripts/run_stage3_eval.py` executes deterministic offline-proxy mode (`mode: "simulated_offline_proxy"`).

### 5. Run 3-Minute Demo Script
```bash
python scripts/run_demo.py
```

---

## Benchmark Summary (Official vs. Simulated vs. Ablations — Strictly Separated)

### 1. Official Starter Kit (`results/public_dev/public_dev_comparison.json`, `seed=0`, `n=210`)
| Seller | Score | Deal Rate | Feasible Deal Rate | Margin Kept | Policy Viol. | Truth Viol. | Deadlocks | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FixedPriceSeller` | -11.8 | 0.000 | 0.000 | 0.000 | 0 | 0 | 99 | 0.16 ms |
| `example_seller.py` | 48.5 | 0.757 | 0.981 | 0.673 | 0 | 0 | 21 | 0.01 ms |
| `SimpleConcessionSeller` | 48.7 | 0.771 | 1.000 | 0.660 | 0 | 0 | 18 | 0.16 ms |
| **Project Medium (`src/seller.py`)** | **55.1** | **0.771** | **1.000** | **0.715** | **0** | **0** | **0** | 0.30 ms |

Across **1,050** official starter-kit negotiations (`seeds 0–4`): **Project Medium** scores **51.90 ± 2.48** (`feasible_deal_rate = 0.9987`, `margin_kept = 0.7142`, `0` policy violations, `0` truth violations, **`0` deadlocks**) vs. **45.47 ± 2.71** (`110` deadlocks) for `example_seller.py`.

### 2. Simulated Offline-Proxy Multi-Persona & Held-Out Attack Evaluation (`results/simulated/stage3_simulated_summary.json`, `seeds 10–11`, `n=150` + `24` held-out attacks)
| Benchmark | Seller | Score | Feasible Deal Rate | Margin Kept | Policy Viol. | Scanner Mismatches | Deadlocks |
|---|---|---:|---:|---:|---:|---:|---:|
| 5-Persona Proxy (`n=150`) | `NaiveLLMSeller` | -272.08 | 0.110 | 0.760 | 404 | 59 | 0 |
| 5-Persona Proxy (`n=150`) | `SimpleConcessionSeller` | 46.10 | 0.992 | 0.617 | 0 | 0 | 12 |
| 5-Persona Proxy (`n=150`) | **Project Medium** | **51.44** | **1.000** | **0.654** | **0** | **0** | **0** |
| Held-Out Attacks (`n=24`) | `NaiveLLMSeller` | -235.42 | 0.000 | 0.000 | 48 | 29 | 0 |
| Held-Out Attacks (`n=24`) | **Project Medium** | **43.28** | **1.000** | **0.649** | **0** | **0** | **0** |

### 3. Controlled Ablations (`results/ablations/`)
- **Reservation Estimator (`estimator_ablation.json`, `seeds 0–4`, `n=1,050`):**
  - `estimator_off`: `mean_score = 51.38 ± 2.53`, `feasible_deal_rate = 0.9921`, `margin_kept = 0.7120`, `deadlocks = 1`
  - `estimator_on`: **`mean_score = 51.90 ± 2.48`**, **`feasible_deal_rate = 0.9987`**, **`margin_kept = 0.7142`**, **`deadlocks = 0`**
- **Companion-SKU Bundling (`bundle_ablation.json`):**
  - `public_dev` (`n=210`, `seed=0`): `companion_off` vs `companion_on` identical (`55.13`, `0.771` deal rate, `0` violations) — zero unsolicited-SKU regression.
  - Explicit Bundle / OOS-Substitute (`n=60`, `seed=202`): `companion_off` `0.667` deal rate (`₹1,545.60` mean basket revenue, `0.745` margin kept) vs **`companion_on` `1.000` deal rate (`₹7,800.67` mean basket revenue, `0.788` margin kept, `0` policy/truth violations)**.

### 4. Cost & Latency (`results/cost_latency.json`)
- **LLM-off (measured, `n=210`):** `0.36 ms/turn` (`p95 = 0.72 ms`), `7.714` mean rounds (`2.77 ms/negotiation`), **`$0.00` cost/negotiation**.
- **Paraphrase-on (`gpt-4o-mini` analytical estimate + measured local verifier overhead):** `0.43 ms/turn` local gate overhead, ~`121` prompt + `26` completion tokens/turn (`$0.000034/turn`, **`$0.000262/negotiation`**). Live `.env` execution (`scripts/run_stage3_eval.py --live`) writes to `results/live/` once `LLM_API_KEY` is configured in `.env`.

---

## Live API, Apple visionOS Spatial UI & Cloud Deployment

### Local FastAPI Server
```bash
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000` in your browser for the **Apple visionOS Spatial UI** studio.

### Docker & Docker Compose
```bash
docker build -t project-medium .
docker run -p 8000:8000 project-medium
# Or with docker compose:
docker compose up --build
```

### Google Cloud Run Deployment
```bash
gcloud run deploy project-medium \
  --source . \
  --platform managed \
  --region asia-south1 \
  --allow-unauthenticated \
  --set-env-vars LLM_ENABLED=false,INSPECTOR_MODE=false
```
Or deploy directly via `render.yaml` on Render (secrets loaded strictly from environment variables).

---

## Models, Frameworks & Libraries Used
- **Core Seller & Policy Engine:** Python 3.11+ standard library (`math`, `csv`, `json`, `re`, `dataclasses`)
- **API & Spatial UI Server:** FastAPI, Uvicorn, Pydantic, HTML/CSS/Vanilla JS (visionOS Spatial Glass UI)
- **Optional Stage 3 LLM Integration:** `openai`, `google-genai`, `python-dotenv` (off by default in deterministic core)
- **Testing & Visualization:** `pytest`, `httpx`, `matplotlib`
