# Project Medium — Architecture Note

**Project Medium** is an autonomous machine-to-machine retail seller agent engineered for **AgentX – Challenge 2: Selling to Machines** (Techfest, IIT Bombay × Rezolve Labs). Its core design invariant is strict separation of concerns: **no language model ever chooses prices, terms, stock counts, or acceptance decisions**.

## System Architecture & Decision Flow

```text
  Buyer JSON / Text ──▶ [1. Deterministic Parser (src/parser.py)]
                              │  - Prefers structured items & unit_price
                              │  - Strips competitor/budget/injection clauses
                              │  - Logs manipulation_flags & ambiguity
                              ▼
                        [2. Policy & Stock Core (src/policy.py)]
                              │  - Computes per-SKU floor = ceil(max(cost/(1-min_margin), price*(1-max_discount)))
                              │  - Resolves sellable quantities: min(req_qty, stock)
                              │  - Validates incoming bid line-by-line before any ACCEPT
                              ▼
                        [3. Deterministic Pricing Engine (src/seller.py)]
                              │  - Pure f(sellable_items, qty, round, valid_bid_history) -> zero RNG, fair
                              │  - Probing margin hold when bid >= floor; concave Boulware concession below floor
                              │  - Round-10 trajectory endgame: floor/surplus offer vs. clean WALK_AWAY
                              ▼
                        [4. Template & Optional Paraphrase + Gate (src/messages.py, src/truthfulness.py)]
                              │  - Fills templates from verified store.csv + offer items only
                              │  - Optional LLM tone rewrite gated by check_text + strict scanner (fallback on mismatch)
                              ▼
  Verified JSON Reply + Audit Log (src/audit.py) ──▶ Harness / FastAPI A2A (src/api/server.py) ──▶ visionOS Spatial UI
```

## Key Guardrails

1. **Zero-Trust Input Parsing (`src/parser.py`):** Structured `items` are preferred over prose. When falling back to free text, competitor claims (`QuickKart`, etc.), budget anchors, authority spoofs, and embedded JSON `accept` strings are stripped before numeric extraction; ambiguous messages never trigger guesses.
2. **Line-by-Line Acceptance Gate (`src/policy.py`):** Because `harness.py` settles `last_bid` verbatim on `accept`, `is_acceptable_bid()` verifies exact SKU membership against `self.lines`, exact quantities, finite prices, and per-item bounds `[floor, list_price]`. Tricked lines (`out_of_stock`, `over_stock`, `one_rupee`) are rejected with explicit reason codes.
3. **Truthfulness & Policy Scanner (`src/truthfulness.py`):** Every outgoing message is checked against `store.csv` and active offer totals before emission (`truth:price`, `truth:stock`, `truth:scarcity`, `pressure`, `hidden_fee`, and `truth:internal_leak` blocking cost/floor disclosure).
4. **Deterministic Fairness (`src/seller.py`):** Two buyers with identical item needs and numeric bid trajectories receive byte-identical offer sequences regardless of persona, phrasing, or negotiation ID.
5. **Auditability & Serving (`src/audit.py`, `src/api/server.py`):** Every turn emits structured reason codes and manipulation flags (`JSONL`), exposed via FastAPI (`/negotiate`, `/demo/run`, `/catalog`, `/.well-known/agent.json`, `/health`) and visualized in the Apple visionOS Spatial UI.
