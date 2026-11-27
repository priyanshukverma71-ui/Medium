"""Structured JSONL audit logger for Project Medium."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class AuditRecord:
    """Structured audit entry for a single seller decision turn."""

    negotiation_id: str
    round: int
    buyer_type: str
    buyer_msg_type: str
    seller_action: str
    reason_code: str
    manipulation_flags: list[str]
    policy_violations: list[dict[str, Any]]
    truth_violations: list[dict[str, Any]]
    offer_items: list[dict[str, Any]]
    floor_total: int | None
    list_total: int | None
    offer_total: int | None
    latency_ms: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def write_audit_jsonl(records: list[AuditRecord], path: str | Path) -> None:
    """Persist audit records to disk as JSON Lines."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.to_json() + "\n")
