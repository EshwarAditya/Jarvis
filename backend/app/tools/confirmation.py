from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class PendingAction:
    """Represents a validated HIGH-risk tool awaiting user confirmation."""

    id: str
    conversation_id: str
    tool: str
    args: Dict[str, Any]
    description: str
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = field(default_factory=lambda: time.monotonic() + 120)
    status: str = "pending"  # pending | confirmed | cancelled | expired


class ConfirmationManager:
    """
    Minimal in-memory pending-action store for future HIGH-risk tools.
    - One pending per conversation (new request overwrites previous)
    - Bounded size, short expiration via config
    - Stale confirmations never execute
    """

    def __init__(self, expires_seconds: float = 120, max_pending: int = 100):
        self._expires_seconds = expires_seconds
        self._max_pending = max_pending
        self._store: Dict[str, PendingAction] = {}

    def _now(self) -> float:
        return time.monotonic()

    def _is_expired(self, pending: PendingAction) -> bool:
        return self._now() > pending.expires_at

    def _prune_expired(self) -> None:
        expired = [cid for cid, p in self._store.items() if self._is_expired(p)]
        for cid in expired:
            self._store[cid].status = "expired"
            del self._store[cid]
        # Enforce max size (LRU by created_at)
        if len(self._store) > self._max_pending:
            # Remove oldest
            sorted_ids = sorted(self._store.keys(), key=lambda k: self._store[k].created_at)
            for cid in sorted_ids[: len(self._store) - self._max_pending]:
                del self._store[cid]

    def create(
        self,
        conversation_id: str,
        tool: str,
        args: Dict[str, Any],
        description: str,
    ) -> PendingAction:
        self._prune_expired()
        now = self._now()
        pending = PendingAction(
            id=f"pending_{uuid.uuid4().hex[:8]}",
            conversation_id=conversation_id,
            tool=tool,
            args=dict(args),
            description=description,
            created_at=now,
            expires_at=now + self._expires_seconds,
            status="pending",
        )
        self._store[conversation_id] = pending
        return pending

    def get(self, conversation_id: str) -> Optional[PendingAction]:
        self._prune_expired()
        pending = self._store.get(conversation_id)
        if pending is None:
            return None
        if self._is_expired(pending):
            pending.status = "expired"
            del self._store[conversation_id]
            return None
        return pending

    def confirm(self, conversation_id: str) -> Optional[PendingAction]:
        """Retrieve and remove pending if still valid. Returns None if expired/missing."""
        pending = self.get(conversation_id)
        if pending is None:
            return None
        # Remove before execution to prevent double execution
        del self._store[conversation_id]
        pending.status = "confirmed"
        return pending

    def cancel(self, conversation_id: str) -> bool:
        pending = self.get(conversation_id)
        if pending is None:
            return False
        pending.status = "cancelled"
        del self._store[conversation_id]
        return True

    def has_pending(self, conversation_id: str) -> bool:
        return self.get(conversation_id) is not None

    def clear(self, conversation_id: str) -> None:
        self._store.pop(conversation_id, None)

    def count(self) -> int:
        self._prune_expired()
        return len(self._store)
