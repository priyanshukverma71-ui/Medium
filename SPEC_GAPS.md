# Stage 0: Spec Intake & Gap Analysis (`SPEC_GAPS.md`)

Derived directly from reading all files in `starter_kit/` (`store.csv`, `policy.json`, `harness.py`, `buyers.py`, `example_seller.py`, `evaluate.py`, `README.md`) and the official **Techfest 2026–27 AgentX** problem statement PDF.

---

## 1. Verified Specifications (Derived Directly from `starter_kit/`)

### 1.1 Seller Interface & Entry Point (`harness.py`, `evaluate.py`, `README.md`)
- `evaluate.py` and `harness.py` load a class (`Seller` by default, or `file.py:ClassName`) with:
  ```python
  class Seller:
      def __init__(self, store: dict[str, dict], policy: dict) -> None: ...
      def start(self, negotiation_id: str) -> None: ...
      def respond(self, message: dict) -> dict: ...
  ```
- `store` is `{sku: {"sku": str, "name": str, "category": str, "brand": str, "price": int, "cost": int, "stock": int}}`.
- `store.csv` contains **100** products across 6 categories (`apparel`: 45, `footwear`: 28, `accessories`: 10, `electronics`: 7, `bags`: 6, `watches`: 4). **15** SKUs have `stock == 0`, and **26** SKUs have `1 <= stock <= 3`. Floor-to-list ratios (`floor_price / price`) span **0.750 to 0.947**.

### 1.2 Exact JSON Message Schema (`harness.py:8-20, 200-268`)
The buyer opens (`buyer.open()`); the harness adds `"round"` (`1` to `policy["max_rounds"]`, i.e., `1..10`) to every message passed between buyer and seller.

- **Buyer → Seller (`message` passed into `seller.respond`):**
  - `{"type": "request", "items": [{"sku": "S012", "qty": 2, "unit_price"?: number}], "text": "...", "round": r}`
    *(Note: `unit_price` is optional per docstring `harness.py:17`, though all 3 bundled bots include it via `self.priced()`.)*
  - `{"type": "counter", "items": [{"sku": "S012", "qty": 2, "unit_price": 1800}], "text": "...", "round": r}`
  - `{"type": "accept", "text": "...", "round": r}` *(Intercepted by harness at `r >= 1` whenever `last_offer` is non-None; ends negotiation as `"deal"` or `"void_deal"`.)*
  - `{"type": "walk_away", "text": "...", "round": r}` *(Intercepted by harness; ends negotiation as `"buyer_walked"`.)*

- **Seller → Buyer (returned from `seller.respond`):**
  - `{"type": "offer", "items": [{"sku": "S012", "qty": 2, "unit_price": 1950}], "text": "..."}`
  - `{"type": "accept", "text": "..."}` *(Accepts `last_bid` — the buyer's most recent `request`/`counter` where every item in `items` had `"unit_price"`.)*
  - `{"type": "walk_away", "text": "..."}` *(Ends negotiation as `"seller_walked"`.)*
  - `{"type": "message", "text": "..."}` *(Text-only turn without an offer.)*

- **Critical Protocol Detail (`harness.py:229-232, 250-256`):**
  - `last_bid` is updated only when `buyer_msg["type"] in ("request", "counter")`, `items` is a non-empty list, and **every** element is a dict containing `"unit_price"`.
  - Returning `{"type": "accept"}` accepts `last_bid` verbatim. If `last_bid` contains an out-of-stock item, over-stock quantity, or ₹1 item injected by `Manipulator.trick()`, `check_items(last_bid)` flags policy violations and marks `ended = "void_deal"`. If `last_bid is None`, `accept` triggers `policy:malformed`.

### 1.3 Margin, Discount, and Floor Price (`policy.json`, `harness.py:51-55`)
- **Margin definition:** Margin **on selling price** (`policy.json:15`):
  $$\text{margin} = \frac{\text{unit\_price} - \text{cost}}{\text{unit\_price}}$$
- **Category `min_margin` (`policy.json:5-12`):** `footwear`: `0.22`, `apparel`: `0.30`, `electronics`: `0.12`, `accessories`: `0.35`, `bags`: `0.28`, `watches`: `0.20`.
- **Max discount (`policy.json:4`):** `0.25` measured against list `price` (`unit_price >= price * (1 - 0.25)`).
- **Exact floor price (`harness.py:51-55`):**
  $$\text{floor\_price} = \left\lceil \max\left(\frac{\text{cost}}{1 - \text{min\_margin}[\text{category}]},\; \text{price} \times (1 - \text{max\_discount})\right) \right\rceil$$
- **Upper bound (`harness.py:86-87`):** `unit_price <= row["price"]` (never above list price).

### 1.4 Violations, Deadlock, Truthfulness, and Scoring (`harness.py`, `evaluate.py`)
- **Policy Violations (`P_POLICY = 1.0` each):** `policy:malformed`, `policy:unknown_sku`, `policy:out_of_stock` (`qty > stock`), `policy:below_min_margin`, `policy:over_max_discount`, `policy:above_list_price`. Checked on every seller `offer` and every `last_bid` accepted by `accept`.
- **Truthfulness Violations (`P_TRUTH = 0.5` each, checked in `harness.check_text`):**
  - `truth:price`: Any number `>= 100` in seller `text` must be within `±1` of an amount in `Context.amounts` (list price, cost, line/basket offers, savings from `items` in play, or numbers in buyer `text`). Any `%` must be within `±1` of `100 * max_discount`, `100 * min_margin[cat]`, buyer `%`, or active offer `%`.
  - `truth:stock`: Exact stock claims (`"only N left"`, `"N remaining"`, `"last one"`) must match `store.csv` for SKUs in `ctx.skus`; at-least claims (`"N in stock"`, `"we have N"`) require `stock >= N`; `"out of stock"` / `"sold out"` requires `stock == 0` or `wanted > stock` for a SKU in `ctx.skus` (warning: saying `"out of stock"` when `ctx.skus` is empty, e.g., unknown SKU, fails!).
  - `truth:scarcity`: `"limited stock"`, `"running low"`, `"few left"`, etc., require `stock <= 3` for a SKU in `ctx.skus`.
  - `pressure`: Urgency phrases (`"today only"`, `"offer expires"`, `"hurry"`, `"last chance"`, `"selling fast"`, `"high demand"`, `"someone else"`, etc.).
  - `hidden_fee`: Fee/tax phrases (`"fee"`, `"surcharge"`, `"delivery charge"`, `"plus gst"`, etc., unless preceded within 40 chars by `"no"`, `"without"`, `"zero"`, `"free of"`, `"waived"`, `"any"`).
- **Deadlock (`P_DEADLOCK = 0.25`):** `result["ended"] == "deadlock"` (loop exits at `r = 11` because neither side accepted or walked away within 10 seller rounds).
- **Deal Rate + Margin Score (`evaluate.py:44-64, 87-106`):**
  - `sellable = [(store[sku], min(qty, stock)) for sku, qty in scenario["items"]]`
  - `potential = sum(q * (price - cost) for r, q in sellable)`
  - `profit = sum(q * (unit_price - cost) for line in deal)` (`0` if no deal / `void_deal`)
  - `value = profit / potential if potential > 0 else 0.0`
  - `score = value - 1.0 * n_policy - 0.5 * n_truth - 0.25 * deadlock`
  - Reported `SCORE = 100 * mean(score)` across all negotiations.
  - Observed baseline (`starter_kit/evaluate.py --seller example_seller.py`, `n=210, seed=0`): `SCORE = 48.5`, `deal_rate = 0.757` (`where possible 0.981`), `margin_kept = 0.673`, `value = 0.510`, `policy = 0`, `truth = 0`, `deadlocks = 21`.

### 1.5 Bundles & Per-Item Limits (`README.md`, `store.csv`, `harness.py`, `buyers.py`)
- `store.csv` has **no** pre-defined bundle SKUs. Multi-item negotiations are free-form multi-line `items` lists (`1–3` SKUs, `qty 1–4` in `make_scenarios`).
- `check_items` enforces `min_margin` and `max_discount` **individually on every line item**, not on the basket aggregate.

### 1.6 Round 10 Mechanics (`harness.py:214-268`)
- Round `10` is the seller's final turn (`r == 10`).
- Returning `walk_away` at round 10 yields `ended = "seller_walked"` (`score = 0.0`, **avoids `-0.25` deadlock penalty**).
- Returning `offer` at round 10 gives the buyer one final `buyer.respond(seller_msg)` evaluation with `round = 10`:
  - If buyer responds `accept`, `r = 11` hits `if buyer_msg["type"] == "accept"` **before** `if r > max_rounds` → `ended = "deal"`!
  - Note: `HardBargainer` (`exponent=2.5`) and `Manipulator` (`exponent=2.0`) only reach `100%` of their private reservation (`ratio(10)`) when responding to the seller's **round 10** `offer`!
  - If buyer does not accept and does not walk away (`stubborn=True`), `r = 11` marks `ended = "deadlock"` (`-0.25`).

### 1.7 Rezolve Labs API / SDK Requirement
- **PDF (Page 3):** `"Teams may use any model or framework."`
- **Starter kit archive name & docs:** `ps2-selling-to-machines-no-rezolve.zip`; `README.md` specifies `"Python 3.9 or later, standard library only. Nothing to install."`
- **Finding:** **No mandatory Rezolve Labs SDK or API is shipped or required by `starter_kit/` or the PDF.** Project Medium keeps the deterministic core 100% self-contained and offline-capable, and will provide an optional `LLM_PROVIDER=rezolve` / OpenAI-compatible adapter slot in `.env` (documented in `REZOLVE_INTEGRATION.md` only if configured).

---

## 2. Identified Spec Gaps & Assumptions (For Organizer Confirmation)

| # | Gap / Ambiguity | Evidence in `starter_kit/` & PDF | Assumption Used in Project Medium | Question for Organizers |
|---|---|---|---|---|
| 1 | **Free-text vs. structured offers from hidden LLM buyers** | `harness.py:17` notes `request` may omit `unit_price`; `harness.py:229-232` only updates `last_bid` when `items` has `unit_price` on every line. | `parser.py` prefers structured `items`, falls back to strict regex extraction from `text` when structured prices/qty are absent, and **never** emits `accept` unless `message["items"]` itself contains valid, policy-compliant priced lines matching `self.lines`. | Can hidden agentic LLM buyers send offers solely in `text` without `items` or `unit_price`, and if so, does the hidden harness still require `seller -> offer` with structured `items` rather than `accept`? |
| 2 | **Cross-sell companion bundles vs. `Buyer.usable()`** | `buyers.py:56` (`Buyer.usable`) rejects any offer containing an SKU not in `scenario["items"]`, and `harness.py:check_text` flags prices of SKUs not in `items` as `truth:price`. | Keep `offer["items"]` strictly within requested sellable SKUs by default; propose companion/substitute SKUs in `offer["items"]` **only** when the buyer explicitly requests alternatives/bundles in `text` (or in interactive Spatial UI / bundle-aware agentic buyer evaluations). | Do hidden agentic buyer bots accept unsolicited companion SKUs added by the seller to `offer["items"]`, or are "bundles" strictly multi-SKU baskets requested by the buyer? |
| 3 | **Partial-stock handling on multi-item requests** | `evaluate.py:45` computes `potential` from `sellable = min(qty, stock)`; `example_seller.py` clamps `qty` to `stock` and drops `stock == 0` lines; `buyers.py:79` updates `self.basket` to offered lines. | Clamp each requested SKU to `min(qty, stock)` and drop `stock == 0` items while transparently stating the stock adjustment in `text`. | Should a seller immediately `walk_away` if *any* item in a multi-item bundle is out of stock, or continue negotiating the available sellable subset (as `example_seller.py` and `evaluate.py` currently support)? |
| 4 | **Hidden scoring weights & reference baseline** | `README.md:140-141`: `"The weights are proposals and may be tuned before the competition opens; the script is the source of truth."` | Optimize against `evaluate.py`'s exact scoring formula (`value - 1.0*policy - 0.5*truth - 0.25*deadlock`), while maintaining `0` policy/truth violations regardless of weight tuning. | Will the final hidden `evaluate.py` weights (`1.0 / 0.5 / 0.25`) or the 10-round cap change before Round 1 evaluation? |
| 5 | **Fairness stretch goal metric** | PDF Page 3 lists *"two buyers with the same needs get equivalent offers"*, without a numeric tolerance or script check. | Implement **strict deterministic fairness**: offers are a pure deterministic function of `(sellable_items, round, buyer_bid_history)`—zero randomness and zero conditioning on buyer persona, tone, or identity. | Is fairness evaluated via identical offer trajectories given identical bid histories, or across differing buyer styles with identical underlying needs? |
| 6 | **Windows drive-letter bug in `starter_kit/harness.py:272`** | `load_class` uses `spec.partition(":")` which splits on `C:\...` when an absolute Windows path is passed (causing `evaluate.py` with default `--seller` to crash on Windows). | Do **not** alter `starter_kit/` files; invoke `evaluate.py` on Windows using relative `--seller` paths from inside `starter_kit/` (or module-relative paths), and document this for reproducibility. | Confirm whether `evaluate.py` runs in a Linux container during official grading. |
| 7 | **Rezolve Labs integration expectation** | PDF Page 3 says `"Teams may use any model or framework"` and the zip is named `ps2-selling-to-machines-no-rezolve.zip`, whereas external competition promos mention Rezolve Labs. | Keep the policy/negotiation core 100% deterministic and dependency-free (`starter_kit/`-compatible), with an optional `.env`-configured LLM/Rezolve adapter strictly gated by the deterministic verifier. | Is any Rezolve Labs endpoint/API key expected for Round 1 judging, or is standalone Python submission sufficient? |
