"""Human-in-the-loop approval queue.

The agent graph pauses at the `approve` gate when a plan is expensive (many MCP calls against the
120/min budget), touches history backfills, or wants to export something outward (alert/trade-plan
note). Nothing proceeds until a human approves or rejects through the dashboard / API.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field


@dataclass
class Approval:
    id: str
    kind: str                # "bulk_fetch" | "history_backfill" | "export_note"
    summary: str
    payload: dict
    status: str = "pending"  # pending | approved | rejected
    created: float = field(default_factory=time.time)
    decided: float | None = None
    reviewer_note: str = ""


class ApprovalQueue:
    def __init__(self) -> None:
        self._items: dict[str, Approval] = {}
        self._lock = threading.Lock()

    def request(self, kind: str, summary: str, payload: dict) -> Approval:
        a = Approval(uuid.uuid4().hex[:10], kind, summary, payload)
        with self._lock:
            self._items[a.id] = a
        return a

    def decide(self, approval_id: str, approve: bool, note: str = "") -> Approval:
        with self._lock:
            a = self._items[approval_id]
            if a.status != "pending":
                return a
            a.status = "approved" if approve else "rejected"
            a.decided = time.time()
            a.reviewer_note = note
            return a

    def get(self, approval_id: str) -> Approval | None:
        return self._items.get(approval_id)

    def list(self) -> list[dict]:
        with self._lock:
            return [asdict(a) for a in sorted(self._items.values(), key=lambda x: -x.created)]


def needs_approval(plan_calls: int, budget: int, uses_history: bool, exports: bool) -> str | None:
    if exports:
        return "export_note"
    if uses_history:  # history pulls are multi-snapshot and paged: always a human decision
        return "history_backfill"
    if plan_calls > budget:
        return "bulk_fetch"
    return None
