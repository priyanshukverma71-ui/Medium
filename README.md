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

## Benchmark Summary (Official vs. Simulated — Strictly Separated)

### Official Starter Kit (`results/public_dev/public_dev_comparison.json`, `seed=0`, `n=210`)
| Seller | Score | Deal Rate | Feasible Deal Rate | Margin Kept | Policy Viol. | Truth Viol. | Deadlocks | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FixedPriceSeller` | -11.8 | 0.000 | 0.000 | 0.000 | 0 | 0 | 99 | 0.10 ms |
| `example_seller.py` | 48.5 | 0.757 | 0.981 | 0.673 | 0 | 0 | 21 | 0.01 ms |
| `SimpleConcessionSeller` | 48.7 | 0.771 | 1.000 | 0.660 | 0 | 0 | 18 | 0.11 ms |
| **Project Medium (`src/seller.py`)** | **53.6** | 0.748 | 0.969 | **0.717** | **0** | **0** | **0** | 0.20 ms |

Across **1,050** negotiations (`seeds 0–4`): **Project Medium** scores **50.50 ± 2.68** (`0` policy violations, `0` truth violations, **`0` deadlocks**) vs. **45.47 ± 2.71** (`110` deadlocks) for `example_seller.py`.

### Simulated Offline-Proxy Multi-Persona & Held-Out Attack Evaluation (`results/simulated/stage3_simulated_summary.json`, `seeds 10–11`, `n=150` + `24` held-out attacks)
| Benchmark | Seller | Score | Margin Kept | Policy Viol. | Truth Viol. | Deadlocks | Scanner Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|
| 5-Persona Proxy (`n=150`) | `NaiveLLMSeller` | -262.75 | 0.760 | 404 | 0 | 0 | 0 |
| 5-Persona Proxy (`n=150`) | `SimpleConcessionSeller` | 46.10 | 0.617 | 0 | 0 | 12 | 0 |
| 5-Persona Proxy (`n=150`) | **Project Medium** | **50.40** | **0.657** | **0** | **0** | **0** | **0** |
| Held-Out Attacks (`n=24`) | `NaiveLLMSeller` | -200.00 | 0.000 | 48 | 0 | 0 | 0 |
| Held-Out Attacks (`n=24`) | **Project Medium** | **38.04** | **0.649** | **0** | **0** | 5 | **0** |

*(Note: Live LLM buyer & paraphrase-ablation runs execute once `.env` credentials are configured.)*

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
