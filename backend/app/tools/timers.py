"""In-memory countdown timers & reminders inspired by JARVIS-master `timers.py`."""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .interface import ToolInterface, ToolPermission, ToolResult


@dataclass
class TimerEntry:
    id: str
    label: str
    duration_seconds: float
    created_at: float
    due_at: float
    cancelled: bool = False
    fired: bool = False

    def remaining(self, now: float | None = None) -> float:
        cur = time.monotonic() if now is None else now
        return max(0.0, self.due_at - cur)

    def to_dict(self, now: float | None = None) -> Dict[str, Any]:
        cur = time.monotonic() if now is None else now
        rem = self.remaining(cur)
        if not self.cancelled and rem <= 0.0:
            self.fired = True
        return {
            "id": self.id,
            "label": self.label,
            "duration_seconds": self.duration_seconds,
            "remaining_seconds": round(rem, 2),
            "fired": self.fired,
            "cancelled": self.cancelled,
        }


class TimerManager:
    """Thread-safe timer manager supporting set, list, due check, and cancel."""

    def __init__(self, on_fire: Optional[Callable[[TimerEntry], None]] = None, clock: Callable[[], float] = time.monotonic):
        self._lock = threading.Lock()
        self._timers: Dict[str, TimerEntry] = {}
        self._on_fire = on_fire
        self._clock = clock

    def set_timer(self, seconds: float, label: str = "Timer") -> TimerEntry:
        secs = float(seconds)
        if secs <= 0 or secs > 86400:
            raise ValueError("seconds must be between 0 and 86400 (24 hours).")
        now = self._clock()
        entry = TimerEntry(
            id=uuid.uuid4().hex[:8],
            label=(label or "Timer").strip()[:100],
            duration_seconds=secs,
            created_at=now,
            due_at=now + secs,
        )
        with self._lock:
            self._timers[entry.id] = entry
        return entry

    def list_timers(self, *, active_only: bool = False) -> List[Dict[str, Any]]:
        now = self._clock()
        with self._lock:
            out = [t.to_dict(now) for t in self._timers.values()]
        if active_only:
            out = [t for t in out if not t["cancelled"] and not t["fired"]]
        return out

    def pop_due(self) -> List[TimerEntry]:
        now = self._clock()
        due: List[TimerEntry] = []
        with self._lock:
            for t in self._timers.values():
                if not t.cancelled and not t.fired and now >= t.due_at:
                    t.fired = True
                    due.append(t)
        if self._on_fire:
            for t in due:
                self._on_fire(t)
        return due

    def cancel(self, timer_id: str) -> bool:
        key = (timer_id or "").strip()
        with self._lock:
            if key in self._timers and not self._timers[key].cancelled:
                self._timers[key].cancelled = True
                return True
            for t in self._timers.values():
                if t.label.lower() == key.lower() and not t.cancelled:
                    t.cancelled = True
                    return True
        return False


_GLOBAL_TIMERS = TimerManager()


class TimerTool(ToolInterface):
    """Set, list, check, or cancel countdown timers and reminders."""

    def __init__(self, manager: Optional[TimerManager] = None):
        self._mgr = manager or _GLOBAL_TIMERS

    @property
    def name(self) -> str:
        return "timer"

    @property
    def description(self) -> str:
        return "Set, list, check due, or cancel countdown timers and reminders (actions: set, list, due, cancel)."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["set", "list", "due", "cancel"]},
                "seconds": {"type": "number", "minimum": 0.01, "maximum": 86400},
                "label": {"type": "string"},
                "timer_id": {"type": "string"},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        action = str(args.get("action", "")).strip().lower()
        if action not in ("set", "list", "due", "cancel"):
            return False
        if action == "set":
            secs = args.get("seconds")
            if isinstance(secs, bool) or not isinstance(secs, (int, float)) or not (0 < secs <= 86400):
                return False
        if action == "cancel" and not str(args.get("timer_id") or args.get("label") or "").strip():
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid timer arguments.")
        action = str(kwargs["action"]).strip().lower()
        if action == "set":
            entry = self._mgr.set_timer(float(kwargs["seconds"]), str(kwargs.get("label") or "Timer"))
            return ToolResult(success=True, tool=self.name, data=entry.to_dict())
        if action == "list":
            items = self._mgr.list_timers()
            return ToolResult(success=True, tool=self.name, data={"timers": items, "count": len(items)})
        if action == "due":
            due = [t.to_dict() for t in self._mgr.pop_due()]
            return ToolResult(success=True, tool=self.name, data={"due": due, "count": len(due)})
        target = str(kwargs.get("timer_id") or kwargs.get("label") or "")
        ok = self._mgr.cancel(target)
        return ToolResult(success=ok, tool=self.name, data={"cancelled": ok, "target": target}, error=None if ok else f"Timer '{target}' not found.")
