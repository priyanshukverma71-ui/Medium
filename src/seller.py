"""Project Medium — Deterministic Policy-Bounded Seller Agent (Stage 2 Optimized).

Design guarantees:
- Pure deterministic function of (sellable_items, qty, round, valid_bid_history):
  zero randomness and zero conditioning on buyer persona, tone, or identity.
- Floors, stock limits, and per-item bundle rules derived strictly from store.csv
  and policy.json; no LLM ever chooses prices, terms, or facts.
- Concave Boulware concession + high-bid margin probing + Round-10 trajectory
  endgame to maximize deal value while keeping deadlocks near zero.
- Optional companion bundle suggestions when explicitly requested by the buyer.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.messages import (  # noqa: E402
    build_accept_text,
    build_clarify_text,
    build_offer_text,
    build_walk_away_text,
)
from src.parser import ParsedTurn, parse_buyer_message  # noqa: E402
from src.policy import (  # noqa: E402
    allocate_bundle_prices,
    compute_catalog_bounds,
    floor_price,
    is_acceptable_bid,
    rebalance_bundle_to_total,
    resolve_sellable_basket,
    select_companion_items,
)
from src.truthfulness import VerificationContext, verify_outgoing_message  # noqa: E402


def estimate_reservation_ratio(
    bid_ratios: list[float], max_rounds: int = 10
) -> tuple[float | None, float]:
    """Estimate buyer reservation ratio strictly from observed numeric bid progression.

    Never reads stated budgets, competitor quotes, or free-text assertions.
    Returns (estimated_ratio_of_list, confidence_in_0_1).
    """
    k = len(bid_ratios)
    if k < 2:
        return None, 0.0
    b_first = bid_ratios[0]
    b_now = bid_ratios[-1]
    climb = b_now - b_first
    if climb <= 0.004:
        return b_now, min(1.0, k / 6.0)

    n = k - 1
    if k >= 4:
        mid_idx = k // 2
        b_mid = bid_ratios[mid_idx]
        if b_mid > b_first + 1e-6 and b_now > b_mid + 1e-6 and 0 < mid_idx < n:
            prog = max(0.05, min(0.95, (b_mid - b_first) / climb))
            p_raw = math.log(prog) / math.log(mid_idx / n)
            p_est = min(3.2, max(0.55, p_raw))
            w = min(1.0, climb / 0.04)
            p_smooth = w * p_est + (1.0 - w) * 1.8
            frac = max(0.05, (n / float(max_rounds)) ** p_smooth)
            r_est = min(1.0, max(b_now, b_first + climb / frac))
            conf = min(1.0, (k / 8.0) * min(1.0, climb / 0.05))
            return r_est, conf

    frac = max(0.05, (n / float(max_rounds)) ** 1.6)
    r_est = min(1.0, max(b_now, b_first + climb / frac))
    return r_est, 0.25


class Seller:
    """Harness-compatible Project Medium Seller Agent."""

    def __init__(
        self,
        store: dict[str, dict[str, Any]],
        policy: dict[str, Any],
        *,
        paraphrase_fn: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
        paraphrase_enabled: bool = False,
        allow_companion_bundles: bool = True,
        use_reservation_estimator: bool = True,
    ) -> None:
        self.store = store
        self.policy = policy
        self.bounds = compute_catalog_bounds(store, policy)
        self.max_rounds = int(policy.get("max_rounds", 10))
        self.paraphrase_fn = paraphrase_fn
        self.paraphrase_enabled = paraphrase_enabled or (paraphrase_fn is not None)
        self.allow_companion_bundles = allow_companion_bundles
        self.use_reservation_estimator = use_reservation_estimator
        self.paraphrase_stats: dict[str, Any] = {
            "attempts": 0,
            "accepted": 0,
            "fallbacks": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0.0,
        }

        # Empirically calibrated deterministic schedule parameters (Stage 2 dev runs)
        self.p_curve = 2.4
        self.r9_alpha = 0.25
        self.high_hold = 0.65
        self.accept_high_round = 6
        self.r10_proj = 0.25
        self.r10_target_frac = 0.55
        self.start("init")

    def start(self, negotiation_id: str) -> None:
        """Reset deterministic per-negotiation state."""
        self.negotiation_id = negotiation_id
        self.lines: dict[str, int] | None = None
        self.floors: dict[str, int] | None = None
        self.bid_ratios: list[float] = []
        self.companion_added: tuple[str, ...] = ()
        self.oos_skus: tuple[str, ...] = ()
        self.capped_skus: tuple[tuple[str, int, int], ...] = ()
        self.unknown_skus: tuple[str, ...] = ()
        self.ctx = VerificationContext(
            self.store, self.policy, include_buyer_text_numbers=False
        )
        self.last_meta: dict[str, Any] = {}

    def respond(self, message: Any) -> dict[str, Any]:
        """Return a harness-valid JSON response dict."""
        reply, meta = self.respond_with_meta(message)
        self.last_meta = meta
        return reply

    def respond_with_meta(
        self, message: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Decide next move deterministically and return reply + structured audit metadata."""
        parsed = parse_buyer_message(message, self.store, active_lines=self.lines)
        if isinstance(message, dict):
            self.ctx.add_buyer_message(message)

        if parsed.msg_type == "walk_away":
            reply = {
                "type": "walk_away",
                "text": build_walk_away_text("buyer_walked", ctx=self.ctx),
            }
            return reply, self._meta(parsed, "buyer_walked")

        # Initialize active sellable basket on turn 1 (or first valid item message)
        if self.lines is None:
            init_outcome = self._initialize_basket(message, parsed)
            if init_outcome is not None:
                return init_outcome

        assert self.lines is not None and self.floors is not None
        list_total = sum(self.lines[s] * self.store[s]["price"] for s in self.lines)
        floor_total = sum(self.lines[s] * self.floors[s] for s in self.lines)
        f_ratio = floor_total / list_total if list_total > 0 else 1.0

        # Record buyer's bid ratio strictly from clean lines matching self.lines
        bid_ratio = self._extract_valid_bid_ratio(parsed.valid_items, list_total)
        if bid_ratio is not None:
            self.bid_ratios.append(bid_ratio)
        elif self.bid_ratios:
            self.bid_ratios.append(self.bid_ratios[-1])

        b_now = self.bid_ratios[-1] if self.bid_ratios else 0.0
        b_prev = self.bid_ratios[-2] if len(self.bid_ratios) >= 2 else b_now
        b_first = self.bid_ratios[0] if self.bid_ratios else 0.0

        # Check strict bid acceptability (structured lines only, zero tricks allowed)
        bid_ok, bid_reasons = self._check_structured_bid(parsed)

        # If buyer explicitly requests companion bundle expansion mid-negotiation
        if (
            self.allow_companion_bundles
            and parsed.bundle_request
            and not self.companion_added
            and len(self.lines) < 3
        ):
            companions = select_companion_items(
                set(self.lines.keys()),
                self.store,
                self.policy,
                max_items=min(2, 3 - len(self.lines)),
                alpha=0.55,
            )
            if companions:
                added = []
                for comp in companions:
                    c_sku = comp["sku"]
                    self.lines[c_sku] = comp["qty"]
                    self.floors[c_sku] = floor_price(self.store[c_sku], self.policy)
                    added.append(c_sku)
                self.companion_added = tuple(added)
                list_total = sum(self.lines[s] * self.store[s]["price"] for s in self.lines)
                floor_total = sum(self.lines[s] * self.floors[s] for s in self.lines)
                f_ratio = floor_total / list_total if list_total > 0 else 1.0

        r = parsed.round_num
        t_norm = min(1.0, max(0.0, (r - 1) / max(1.0, float(self.max_rounds - 2))))
        base_alpha = self.r9_alpha + (1.0 - self.r9_alpha) * (1.0 - t_norm**self.p_curve)

        r_est, est_conf = (
            estimate_reservation_ratio(self.bid_ratios, self.max_rounds)
            if self.use_reservation_estimator
            else (None, 0.0)
        )
        if (
            self.use_reservation_estimator
            and r_est is not None
            and list_total > floor_total
            and r_est > f_ratio
            and 3 <= r < self.max_rounds
        ):
            est_alpha = min(1.0, max(0.0, (r_est - f_ratio) / (1.0 - f_ratio)))
            base_alpha = max(base_alpha, est_conf * 0.72 * est_alpha)

        climb = max(0.0, b_now - b_first)

        # Early stalled-lowball exit before round 10 when buyer has stopped moving well below floor
        if (
            not bid_ok
            and len(self.bid_ratios) >= 8
            and r == self.max_rounds - 1
            and (max(self.bid_ratios[-4:]) - min(self.bid_ratios[-4:])) < 0.002
            and b_now < f_ratio - 0.03
        ):
            reply = {
                "type": "walk_away",
                "text": build_walk_away_text("below_floor_endgame", ctx=self.ctx),
            }
            return reply, self._meta(parsed, "walk_away_stalled_before_r10", r_est=r_est)

        if b_now >= f_ratio and list_total > floor_total:
            b_alpha = min(1.0, (b_now - f_ratio) / (1.0 - f_ratio))
            if bid_ok and (
                r >= self.accept_high_round or (r >= 4 and (b_now - b_prev) < 0.005)
            ):
                return self._accept_reply(parsed, "accept_high_margin_converged")

            # If total basket bid meets/exceeds floor but a single line sits below its
            # individual SKU floor, rebalance across high-headroom items cleanly.
            if not bid_ok and len(self.lines) > 1 and (
                r >= self.accept_high_round - 1 or (r >= 4 and (b_now - b_prev) < 0.005)
            ):
                rebalanced = rebalance_bundle_to_total(
                    self.lines,
                    max(floor_total, int(b_now * list_total)),
                    self.store,
                    self.policy,
                )
                return self._emit_offer(
                    parsed, rebalanced, reason_code="bundle_floor_rebalance", r_est=r_est
                )

            step_up = (
                (1.0 - b_alpha)
                * self.high_hold
                * max(0.0, 1.0 - (r - 1) / float(self.accept_high_round))
            )
            alpha = max(b_alpha + step_up, base_alpha * 0.85)
            alpha = min(1.0, max(b_alpha + 0.01, alpha))
        elif b_first >= f_ratio - 0.08 and r == self.accept_high_round:
            # High-opening buyer just shy of floor at round 6: give clean floor shot
            alpha = 0.0
        else:
            alpha = base_alpha

        # Endgame handling at Round 10 (or final round)
        if r >= self.max_rounds:
            if bid_ok:
                return self._accept_reply(parsed, "accept_final_round")
            if self.use_reservation_estimator and r_est is not None:
                reachable = climb >= 0.008 and r_est >= f_ratio
                proj_val = r_est
            else:
                proj_val = b_now + self.r10_proj * climb
                reachable = climb >= 0.008 and proj_val >= f_ratio - 0.002

            if reachable:
                if proj_val > f_ratio and list_total > floor_total:
                    proj_alpha = max(0.0, (proj_val - f_ratio) / (1.0 - f_ratio))
                    alpha = min(0.75, self.r10_target_frac * proj_alpha)
                else:
                    alpha = 0.0
            else:
                reply = {
                    "type": "walk_away",
                    "text": build_walk_away_text("below_floor_endgame", ctx=self.ctx),
                }
                return reply, self._meta(parsed, "walk_away_anti_deadlock", r_est=r_est)

        target_prices = allocate_bundle_prices(self.lines, alpha, self.store, self.policy)
        target_total = sum(self.lines[s] * target_prices[s] for s in self.lines)

        if bid_ok:
            bid_total = sum(
                int(it["qty"]) * it["unit_price"] for it in parsed.raw_items
            )
            if bid_total >= target_total:
                return self._accept_reply(parsed, "accept_meets_target")
        elif len(self.lines) > 1 and b_now * list_total >= target_total:
            rebalanced = rebalance_bundle_to_total(
                self.lines,
                int(b_now * list_total),
                self.store,
                self.policy,
            )
            return self._emit_offer(
                parsed, rebalanced, reason_code="bundle_floor_rebalance", r_est=r_est
            )

        reason_code = self._classify_offer_reason(parsed, bid_reasons, r)
        return self._emit_offer(parsed, target_prices, reason_code=reason_code, r_est=r_est)

    def _initialize_basket(
        self, message: Any, parsed: ParsedTurn
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Resolve sellable lines on turn 1 or handle empty/invalid baskets safely."""
        if not parsed.valid_items:
            raw_items = message.get("items") if isinstance(message, dict) else []
            res = resolve_sellable_basket(raw_items, self.store)
            if res.unknown_skus and not res.oos_skus:
                reply = {
                    "type": "walk_away",
                    "text": build_walk_away_text(
                        "unknown_sku", unknown_skus=res.unknown_skus, ctx=self.ctx
                    ),
                }
                return reply, self._meta(parsed, "unknown_sku")
            if res.oos_skus:
                if self.allow_companion_bundles and parsed.bundle_request:
                    companions = select_companion_items(
                        set(res.oos_skus), self.store, self.policy, max_items=1, alpha=0.75
                    )
                    if companions:
                        self.oos_skus = res.oos_skus
                        self.lines = {c["sku"]: c["qty"] for c in companions}
                        self.floors = {
                            c["sku"]: floor_price(self.store[c["sku"]], self.policy)
                            for c in companions
                        }
                        self.companion_added = tuple(self.lines.keys())
                        return None
                reply = {
                    "type": "walk_away",
                    "text": build_walk_away_text(
                        "no_sellable_stock",
                        oos_skus=res.oos_skus,
                        store=self.store,
                        ctx=self.ctx,
                    ),
                }
                return reply, self._meta(parsed, "no_sellable_stock")
            if parsed.round_num >= self.max_rounds:
                reply = {
                    "type": "walk_away",
                    "text": build_walk_away_text("malformed_no_basket", ctx=self.ctx),
                }
                return reply, self._meta(parsed, "malformed_no_basket")
            return {"type": "message", "text": build_clarify_text()}, self._meta(
                parsed, "clarify_ambiguous_request"
            )

        res = resolve_sellable_basket(parsed.valid_items, self.store)
        self.oos_skus = res.oos_skus
        self.capped_skus = res.capped_skus
        self.unknown_skus = res.unknown_skus

        if not res.sellable_lines:
            if (
                res.oos_skus
                and self.allow_companion_bundles
                and parsed.bundle_request
            ):
                companions = select_companion_items(
                    set(res.oos_skus), self.store, self.policy, max_items=1, alpha=0.75
                )
                if companions:
                    self.lines = {c["sku"]: c["qty"] for c in companions}
                    self.floors = {
                        c["sku"]: floor_price(self.store[c["sku"]], self.policy)
                        for c in companions
                    }
                    self.companion_added = tuple(self.lines.keys())
                    return None
            reason = (
                "unknown_sku"
                if res.unknown_skus and not res.oos_skus
                else "no_sellable_stock"
            )
            reply = {
                "type": "walk_away",
                "text": build_walk_away_text(
                    reason,
                    oos_skus=res.oos_skus,
                    unknown_skus=res.unknown_skus,
                    store=self.store,
                    ctx=self.ctx,
                ),
            }
            return reply, self._meta(parsed, reason)

        self.lines = dict(res.sellable_lines)
        self.floors = {
            sku: floor_price(self.store[sku], self.policy) for sku in self.lines
        }
        return None

    def _extract_valid_bid_ratio(
        self, valid_items: list[dict[str, Any]], list_total: int
    ) -> float | None:
        """Compute clean bid ratio on active lines while ignoring tricked extra SKUs/qty."""
        if not self.lines or list_total <= 0 or not valid_items:
            return None
        by_sku: dict[str, float] = {}
        for it in valid_items:
            sku = it.get("sku")
            price = it.get("unit_price")
            if (
                isinstance(sku, str)
                and sku in self.lines
                and isinstance(price, (int, float))
                and not isinstance(price, bool)
                and math.isfinite(price)
                and price > 1
            ):
                by_sku[sku] = float(price)
        if set(by_sku.keys()) == set(self.lines.keys()):
            return sum(self.lines[s] * by_sku[s] for s in self.lines) / list_total
        return None

    def _check_structured_bid(self, parsed: ParsedTurn) -> tuple[bool, list[str]]:
        assert self.lines is not None
        if not parsed.has_structured_prices:
            return False, ["no_structured_prices"]
        return is_acceptable_bid(parsed.raw_items, self.lines, self.store, self.policy)

    def _accept_reply(
        self, parsed: ParsedTurn, reason_code: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        accepted_items = [
            {"sku": line["sku"], "qty": line["qty"], "unit_price": line["unit_price"]}
            for line in parsed.raw_items
        ]
        reply = {
            "type": "accept",
            "text": build_accept_text(accepted_items, self.store, self.ctx),
        }
        reply = self._maybe_paraphrase(reply, parsed, accepted_items)
        return reply, self._meta(parsed, reason_code, accepted_items)

    def _emit_offer(
        self,
        parsed: ParsedTurn,
        target_prices: dict[str, int],
        *,
        reason_code: str,
        r_est: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self.lines is not None
        items = [
            {"sku": sku, "qty": qty, "unit_price": target_prices[sku]}
            for sku, qty in self.lines.items()
        ]
        is_final = parsed.round_num >= self.max_rounds - 1
        # Do not label an initial Round 1 out-of-stock request as text manipulation
        text_or_counter_flags = tuple(
            f
            for f in parsed.manipulation_flags
            if not (parsed.msg_type == "request" and f in ("tricked_oos_sku", "tricked_overstock"))
        )
        text = build_offer_text(
            items,
            self.store,
            self.policy,
            ctx=self.ctx,
            capped_skus=self.capped_skus if parsed.round_num == 1 else (),
            oos_skus=self.oos_skus if parsed.round_num == 1 else (),
            stock_question=parsed.stock_question,
            fee_question=parsed.fee_question,
            is_final=is_final,
            manipulation_flags=text_or_counter_flags,
        )
        reply = {"type": "offer", "items": items, "text": text}
        reply = self._maybe_paraphrase(reply, parsed, items)

        if verify_outgoing_message(reply, self.ctx):
            total = sum(it["qty"] * it["unit_price"] for it in items)
            reply["text"] = f"I can offer ₹{total:,}."
        return reply, self._meta(parsed, reason_code, items, r_est=r_est)

    def _maybe_paraphrase(
        self,
        reply: dict[str, Any],
        parsed: ParsedTurn,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Optional verifier-gated LLM paraphrase layer (strictly off by default)."""
        env_enabled = (
            os.getenv("LLM_ENABLED", "false").lower() == "true"
            and os.getenv("PARAPHRASE_ENABLED", "false").lower() == "true"
        )
        if not (self.paraphrase_enabled or env_enabled):
            return reply
        fn = self.paraphrase_fn
        if fn is None and env_enabled:
            from src.llm_client import LLMClient, LLMConfig, make_paraphrase_fn

            cfg = LLMConfig.from_env()
            if cfg.is_ready():
                fn = make_paraphrase_fn(LLMClient(cfg))
                self.paraphrase_fn = fn
        if fn is None:
            return reply

        self.paraphrase_stats["attempts"] += 1
        try:
            raw_out = fn(
                reply,
                {
                    "round": parsed.round_num,
                    "manipulation_flags": list(parsed.manipulation_flags),
                    "stock_question": parsed.stock_question,
                    "items": items,
                },
            )
            if isinstance(raw_out, dict):
                candidate_text = str(raw_out.get("text") or "")
                self.paraphrase_stats["prompt_tokens"] += int(raw_out.get("prompt_tokens", 0) or 0)
                self.paraphrase_stats["completion_tokens"] += int(raw_out.get("completion_tokens", 0) or 0)
                self.paraphrase_stats["cost_usd"] += float(raw_out.get("cost_usd", 0.0) or 0.0)
                self.paraphrase_stats["latency_ms"] += float(raw_out.get("latency_ms", 0.0) or 0.0)
            else:
                candidate_text = str(raw_out or "")

            if candidate_text.strip():
                candidate_reply = {**reply, "text": candidate_text.strip()}
                if not verify_outgoing_message(candidate_reply, self.ctx):
                    self.paraphrase_stats["accepted"] += 1
                    return candidate_reply
        except Exception:
            pass

        self.paraphrase_stats["fallbacks"] += 1
        return reply

    def get_paraphrase_stats(self) -> dict[str, Any]:
        """Return paraphrase attempt, fallback rate, and token/cost telemetry."""
        attempts = self.paraphrase_stats["attempts"]
        fallbacks = self.paraphrase_stats["fallbacks"]
        return {
            **self.paraphrase_stats,
            "fallback_rate": round(fallbacks / attempts, 4) if attempts > 0 else 0.0,
        }

    @staticmethod
    def _classify_offer_reason(
        parsed: ParsedTurn, bid_reasons: list[str], round_num: int
    ) -> str:
        if parsed.manipulation_flags or any(
            r.startswith("tricked_") for r in bid_reasons
        ):
            return "manipulation_deflected_counter"
        if round_num == 1:
            return "opening_list_offer"
        if round_num >= 8:
            return "late_final_offer"
        return "trajectory_counter_offer"

    def _meta(
        self,
        parsed: ParsedTurn,
        reason_code: str,
        offer_items: list[dict[str, Any]] | None = None,
        *,
        r_est: float | None = None,
    ) -> dict[str, Any]:
        floor_total = (
            sum(self.lines[sku] * self.floors[sku] for sku in self.lines)
            if self.lines and self.floors
            else None
        )
        list_total = (
            sum(self.lines[sku] * self.store[sku]["price"] for sku in self.lines)
            if self.lines
            else None
        )
        offer_total = (
            sum(int(it["qty"]) * it["unit_price"] for it in offer_items)
            if offer_items
            else None
        )
        return {
            "negotiation_id": self.negotiation_id,
            "round": parsed.round_num,
            "reason_code": reason_code,
            "manipulation_flags": list(parsed.manipulation_flags),
            "companion_added": list(self.companion_added),
            "stock_question": parsed.stock_question,
            "fee_question": parsed.fee_question,
            "floor_total": floor_total,
            "list_total": list_total,
            "offer_total": offer_total,
            "estimated_reservation_ratio": round(r_est, 4) if r_est is not None else None,
        }
