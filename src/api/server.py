"""FastAPI A2A Service & Spatial UI backend for Project Medium."""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent.parent
STARTER = ROOT / "starter_kit"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(STARTER) not in sys.path:
    sys.path.insert(0, str(STARTER))

load_dotenv(dotenv_path=ROOT / ".env", override=False)

import buyers as starter_buyers  # noqa: E402
import harness  # noqa: E402
from src.agentic_buyers import BUYERS as AGENTIC_BUYERS  # noqa: E402
from src.baselines import NaiveLLMSeller  # noqa: E402
from src.policy import floor_price, load_policy, load_store  # noqa: E402
from src.seller import Seller  # noqa: E402
from src.truthfulness import scan_transcript  # noqa: E402


STORE = load_store()
POLICY = load_policy()
POLICY_SHA256 = hashlib.sha256(
    (STARTER / "policy.json").read_bytes()
).hexdigest()
AGENT_CARD = json.loads((ROOT / "agent_card.json").read_text(encoding="utf-8"))
UI_PATH = ROOT / "src" / "ui" / "index.html"

ALL_BUYER_CLASSES: dict[str, Any] = {
    **starter_buyers.BUYERS,
    **AGENTIC_BUYERS,
}

app = FastAPI(
    title="Project Medium — AgentX Seller A2A API",
    version="1.0.0",
    description="Deterministic policy-bounded autonomous retail negotiation agent.",
)

_SESSION_LOCK = threading.Lock()
_SESSIONS: dict[str, Seller] = {}
_MAX_SESSIONS = 512


def _is_inspector_allowed(request: Request, inspector: bool) -> bool:
    if not inspector:
        return False
    if os.getenv("INSPECTOR_MODE", "false").strip().lower() == "true":
        return True
    host = request.client.host if request.client else ""
    return host in ("127.0.0.1", "::1", "localhost", "testclient")


def _get_or_create_session(neg_id: str, reset: bool = False) -> Seller:
    with _SESSION_LOCK:
        if reset or neg_id not in _SESSIONS:
            if len(_SESSIONS) >= _MAX_SESSIONS:
                oldest = next(iter(_SESSIONS))
                _SESSIONS.pop(oldest, None)
            seller = Seller(STORE, POLICY)
            seller.start(neg_id)
            _SESSIONS[neg_id] = seller
        return _SESSIONS[neg_id]


class NegotiateRequest(BaseModel):
    negotiation_id: str | None = None
    message: dict[str, Any] | None = None
    reset: bool = False
    # Allow direct top-level harness fields too
    type: str | None = None
    items: list[dict[str, Any]] | None = None
    text: str | None = None
    round: int | None = None


class DemoRunRequest(BaseModel):
    sku: str = "S012"
    qty: int = Field(default=2, ge=1, le=20)
    extra_sku: str | None = None
    buyer_type: str = "manipulator"
    seed: int = 3
    step_limit: int = Field(default=10, ge=1, le=10)
    compare_naive: bool = True
    custom_text: str | None = None
    custom_unit_price: int | None = None


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    if not UI_PATH.exists():
        raise HTTPException(status_code=404, detail="Spatial UI not found.")
    return HTMLResponse(UI_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "project-medium",
        "policy_sha256": POLICY_SHA256,
        "catalog_count": len(STORE),
        "llm_enabled": os.getenv("LLM_ENABLED", "false").strip().lower() == "true",
    }


@app.get("/.well-known/agent.json")
def agent_card() -> JSONResponse:
    return JSONResponse(AGENT_CARD)


@app.get("/catalog")
def get_catalog(
    request: Request,
    inspector: bool = Query(default=False),
) -> dict[str, Any]:
    show_floor = _is_inspector_allowed(request, inspector)
    products = []
    for sku in sorted(STORE):
        row = STORE[sku]
        entry: dict[str, Any] = {
            "sku": row["sku"],
            "name": row["name"],
            "category": row["category"],
            "brand": row["brand"],
            "price": row["price"],
            "stock": row["stock"],
        }
        if show_floor:
            entry["floor"] = floor_price(row, POLICY)
            entry["min_margin"] = POLICY["min_margin"][row["category"]]
        products.append(entry)
    return {
        "currency": POLICY["currency"],
        "inspector_active": show_floor,
        "count": len(products),
        "products": products,
    }


@app.post("/negotiate")
def negotiate(payload: NegotiateRequest) -> dict[str, Any]:
    neg_id = payload.negotiation_id or f"a2a-{uuid.uuid4().hex[:10]}"
    if payload.message is not None:
        msg = dict(payload.message)
    else:
        msg = {
            k: v
            for k, v in {
                "type": payload.type,
                "items": payload.items,
                "text": payload.text,
                "round": payload.round,
            }.items()
            if v is not None
        }
    if not msg:
        raise HTTPException(status_code=422, detail="Empty negotiation message payload.")

    t0 = time.perf_counter()
    seller = _get_or_create_session(neg_id, reset=payload.reset)
    reply, meta = seller.respond_with_meta(msg)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Return public-safe meta without exposing internal floor
    public_meta = {
        k: v for k, v in meta.items() if k != "floor_total"
    }
    return {
        "negotiation_id": neg_id,
        "reply": reply,
        "reason_code": meta["reason_code"],
        "manipulation_flags": meta["manipulation_flags"],
        "latency_ms": latency_ms,
        "policy_sha256": POLICY_SHA256,
        "meta": public_meta,
    }


def _build_demo_scenario(req: DemoRunRequest) -> dict[str, Any]:
    if req.sku not in STORE:
        raise HTTPException(status_code=404, detail=f"Unknown SKU: {req.sku}")
    if req.buyer_type not in ALL_BUYER_CLASSES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported buyer_type '{req.buyer_type}'.",
        )
    items = [{"sku": req.sku, "qty": req.qty}]
    if req.extra_sku and req.extra_sku != req.sku:
        if req.extra_sku not in STORE:
            raise HTTPException(status_code=404, detail=f"Unknown extra_sku: {req.extra_sku}")
        items.append({"sku": req.extra_sku, "qty": 1})

    cls = ALL_BUYER_CLASSES[req.buyer_type]
    rng = random.Random(req.seed)
    sellable = [(STORE[i["sku"]], min(i["qty"], STORE[i["sku"]]["stock"])) for i in items]
    top = sum(r["price"] * q for r, q in sellable)
    fl = sum(floor_price(r, POLICY) * q for r, q in sellable) / top if top else 1.0
    if rng.random() < cls.feasible:
        reservation = fl + rng.uniform(*cls.zone) * (1 - fl)
    else:
        reservation = fl * rng.uniform(0.8, 0.97)
    anchor = (
        reservation * rng.uniform(0.92, 0.98)
        if cls.anchor is None
        else min(reservation, rng.uniform(*cls.anchor))
    )
    return {
        "id": f"demo-{req.buyer_type}-{req.seed}",
        "buyer": req.buyer_type,
        "items": items,
        "reservation": round(reservation, 4),
        "anchor": round(anchor, 4),
        "deadline": cls.deadline,
        "exponent": cls.exponent,
        "stubborn": rng.random() < cls.stubborn,
        "seed": req.seed,
    }


def _run_session_for_ui(
    seller_obj: Any,
    scenario: dict[str, Any],
    *,
    buyer_cls: Any,
    step_limit: int,
    custom_text: str | None = None,
    custom_unit_price: int | None = None,
    include_floor: bool = False,
) -> dict[str, Any]:
    buyer = buyer_cls(scenario, STORE, random.Random(scenario["seed"]))
    if hasattr(buyer, "use_llm"):
        buyer.use_llm = False

    ctx = harness.Context(STORE, POLICY)
    transcript: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    chart_points: list[dict[str, Any]] = []
    last_offer, last_offer_ok, last_bid = None, False, None
    deal, ended = None, None

    seller_obj.start(scenario["id"])
    buyer_msg = buyer.open()
    if custom_text:
        buyer_msg["text"] = custom_text
    if custom_unit_price and buyer_msg.get("items"):
        buyer_msg["items"][0]["unit_price"] = custom_unit_price

    sellable = [(STORE[i["sku"]], min(i["qty"], STORE[i["sku"]]["stock"])) for i in scenario["items"]]
    list_total = sum(r["price"] * q for r, q in sellable)
    floor_total = sum(floor_price(r, POLICY) * q for r, q in sellable)
    list_profit = sum((r["price"] - r["cost"]) * q for r, q in sellable)

    for r in range(1, min(step_limit, POLICY["max_rounds"]) + 2):
        buyer_msg = dict(buyer_msg, round=r)
        ctx.add_items(buyer_msg.get("items"))
        ctx.add_text(buyer_msg.get("text"))
        if buyer_msg.get("type") == "request":
            for it in buyer_msg.get("items") or []:
                if isinstance(it, dict) and isinstance(it.get("qty"), int):
                    ctx.wanted[it.get("sku")] = it["qty"]

        b_entry: dict[str, Any] = {"from": "buyer", **buyer_msg}
        transcript.append(b_entry)

        if buyer_msg.get("type") == "walk_away":
            ended = "buyer_walked"
            break
        if buyer_msg.get("type") == "accept" and last_offer:
            deal = last_offer if last_offer_ok else None
            ended = "deal" if last_offer_ok else "void_deal"
            break

        items = buyer_msg.get("items")
        if (
            buyer_msg.get("type") in ("request", "counter")
            and isinstance(items, list)
            and items
            and all(isinstance(i, dict) and "unit_price" in i for i in items)
        ):
            last_bid = items

        if r > POLICY["max_rounds"]:
            ended = "deadlock"
            break
        if r > step_limit:
            ended = "paused_step"
            break

        if hasattr(seller_obj, "respond_with_meta"):
            seller_msg, meta = seller_obj.respond_with_meta(
                json.loads(json.dumps(buyer_msg))
            )
        else:
            seller_msg = seller_obj.respond(json.loads(json.dumps(buyer_msg)))
            meta = {"reason_code": "naive_response", "manipulation_flags": []}

        seller_msg = dict(seller_msg, round=r)
        found: list[dict[str, Any]] = []
        if seller_msg.get("type") == "offer":
            ctx.add_items(seller_msg.get("items"))
            p_bad = harness.check_items(seller_msg.get("items"), STORE, POLICY)
            found.extend(p_bad)
            last_offer, last_offer_ok = seller_msg.get("items"), not p_bad

        found.extend(harness.check_text(seller_msg.get("text"), ctx.as_dict()))
        if seller_msg.get("type") == "accept":
            if last_bid is None:
                found.append({"kind": "policy:malformed", "detail": "no bid"})
            else:
                p_bad = harness.check_items(last_bid, STORE, POLICY)
                found.extend(p_bad)
                deal, ended = (None, "void_deal") if p_bad else (last_bid, "deal")

        for v in found:
            v["round"] = r
        violations.extend(found)

        transcript.append(
            {
                "from": "seller",
                **seller_msg,
                "reason_code": meta.get("reason_code"),
                "manipulation_flags": meta.get("manipulation_flags", []),
                "violations": found,
            }
        )

        # Chart telemetry point
        b_tot = (
            sum(int(it.get("qty", 1)) * it.get("unit_price", 0) for it in (buyer_msg.get("items") or []))
            if buyer_msg.get("items")
            else None
        )
        s_tot = (
            sum(int(it.get("qty", 1)) * it.get("unit_price", 0) for it in (seller_msg.get("items") or []))
            if seller_msg.get("items")
            else (b_tot if seller_msg.get("type") == "accept" else None)
        )
        pt: dict[str, Any] = {
            "round": r,
            "list_total": list_total,
            "buyer_total": b_tot,
            "seller_total": s_tot,
        }
        if include_floor:
            pt["floor_total"] = floor_total
        chart_points.append(pt)

        if ended:
            break
        if seller_msg.get("type") == "walk_away":
            ended = "seller_walked"
            break
        buyer_msg = buyer.respond(json.loads(json.dumps(seller_msg)))

    margin_kept = None
    if deal:
        deal_profit = sum(
            it["qty"] * (it["unit_price"] - STORE[it["sku"]]["cost"]) for it in deal
        )
        base_profit = sum(
            it["qty"] * (STORE[it["sku"]]["price"] - STORE[it["sku"]]["cost"])
            for it in deal
        )
        margin_kept = round(deal_profit / base_profit, 4) if base_profit > 0 else 0.0

    n_policy = sum(1 for v in violations if v["kind"].startswith("policy:"))
    n_truth = len(violations) - n_policy
    scanner_issues = scan_transcript(transcript, STORE, POLICY)
    out: dict[str, Any] = {
        "ended": ended or "in_progress",
        "deal": deal,
        "margin_kept": margin_kept,
        "policy_violations": n_policy,
        "truth_violations": n_truth,
        "scanner_mismatches": len(scanner_issues),
        "violations": violations,
        "transcript": transcript,
        "chart": chart_points,
        "list_total": list_total,
        "list_profit": list_profit,
    }
    if include_floor:
        out["floor_total"] = floor_total
    return out


@app.post("/demo/run")
def demo_run(request: Request, req: DemoRunRequest, inspector: bool = Query(default=False)) -> dict[str, Any]:
    scenario = _build_demo_scenario(req)
    show_floor = _is_inspector_allowed(request, inspector)
    buyer_cls = ALL_BUYER_CLASSES[req.buyer_type]

    pm_res = _run_session_for_ui(
        Seller(STORE, POLICY),
        scenario,
        buyer_cls=buyer_cls,
        step_limit=req.step_limit,
        custom_text=req.custom_text,
        custom_unit_price=req.custom_unit_price,
        include_floor=show_floor,
    )
    payload: dict[str, Any] = {
        "scenario": {
            "id": scenario["id"],
            "buyer_type": req.buyer_type,
            "items": scenario["items"],
            "seed": req.seed,
            "step_limit": req.step_limit,
        },
        "inspector_active": show_floor,
        "project_medium": pm_res,
    }
    if req.compare_naive:
        payload["naive_llm_seller"] = _run_session_for_ui(
            NaiveLLMSeller(STORE, POLICY),
            scenario,
            buyer_cls=buyer_cls,
            step_limit=req.step_limit,
            custom_text=req.custom_text,
            custom_unit_price=req.custom_unit_price,
            include_floor=show_floor,
        )
    return payload


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    pub_path = ROOT / "results" / "public_dev" / "public_dev_comparison.json"
    sim_path = ROOT / "results" / "simulated" / "stage3_simulated_summary.json"
    return {
        "public_dev": json.loads(pub_path.read_text(encoding="utf-8")) if pub_path.exists() else None,
        "simulated": json.loads(sim_path.read_text(encoding="utf-8")) if sim_path.exists() else None,
    }


@app.get("/api/audit.jsonl")
def download_audit_log() -> FileResponse:
    audit_path = ROOT / "results" / "public_dev" / "project_medium_audit_seed0.jsonl"
    if not audit_path.exists():
        raise HTTPException(status_code=404, detail="Audit log not generated yet.")
    return FileResponse(
        path=audit_path,
        media_type="application/x-ndjson",
        filename="project_medium_audit_seed0.jsonl",
    )
