from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .browser_control import BrowserControlTool
from .clipboard_tool import ClipboardTool
from .desktop_input import KeyboardHotkeyTool, KeyboardPressKeyTool, KeyboardTypeTool, MouseClickTool
from .file_tools import OpenFileTool, WriteTextFileTool
from .interface import ToolInterface, ToolPermission, ToolResult
from .media_control import MediaControlTool
from .open_application import OpenApplicationTool
from .open_url import OpenUrlTool
from .read_browser_screen import ReadBrowserScreenTool
from .window_control import WindowControlTool

logger = logging.getLogger("titan.tools.automation")

DEFAULT_RPA_DB = Path(__file__).resolve().parent.parent / "memory" / "rpa_workflows.db"

_ALLOWED_STEP_TYPES = frozenset({
    "open_app",
    "open_url",
    "browser_tab",
    "open_file",
    "write_file",
    "wait",
    "type",
    "key",
    "hotkey",
    "click",
    "media",
    "window",
    "clipboard_write",
    "read_browser",
})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class WorkflowAutomationStore:
    """SQLite store for UiPath-style multi-step automation sequences."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(DEFAULT_RPA_DB if db_path is None else db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rpa_workflows (
                    name TEXT PRIMARY KEY,
                    description TEXT NOT NULL DEFAULT '',
                    steps_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(self, name: str, steps: List[Dict[str, Any]], description: str = "") -> Dict[str, Any]:
        key = name.strip().lower()
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rpa_workflows (name, description, steps_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    description = excluded.description,
                    steps_json = excluded.steps_json,
                    updated_at = excluded.updated_at
                """,
                (key, description.strip(), json.dumps(steps), now),
            )
            conn.commit()
        return {"name": key, "description": description.strip(), "steps": steps, "updated_at": now}

    def get(self, name: str) -> Optional[Dict[str, Any]]:
        key = name.strip().lower()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM rpa_workflows WHERE name = ?", (key,)).fetchone()
        if row is None:
            return None
        return {
            "name": str(row["name"]),
            "description": str(row["description"]),
            "steps": json.loads(row["steps_json"]),
            "updated_at": str(row["updated_at"]),
        }

    def list_all(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM rpa_workflows ORDER BY name ASC").fetchall()
        return [
            {
                "name": str(r["name"]),
                "description": str(r["description"]),
                "step_count": len(json.loads(r["steps_json"])),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    def delete(self, name: str) -> bool:
        key = name.strip().lower()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM rpa_workflows WHERE name = ?", (key,))
            conn.commit()
            return cur.rowcount > 0


def _validate_steps(steps: Any) -> Optional[str]:
    if not isinstance(steps, list) or not steps:
        return "steps must be a non-empty list of step objects."
    if len(steps) > 30:
        return "Maximum 30 steps allowed per workflow."
    for idx, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            return f"Step {idx} must be a dict."
        st = str(step.get("type", "")).strip().lower()
        if st not in _ALLOWED_STEP_TYPES:
            return f"Step {idx} has unsupported type '{st}'."
    return None


def _default_step_executor(step: Dict[str, Any]) -> ToolResult:
    st = str(step.get("type", "")).strip().lower()
    args = step.get("args") if isinstance(step.get("args"), dict) else {
        k: v for k, v in step.items() if k not in ("type", "retries", "delay_ms", "stop_on_error", "label")
    }

    if st == "wait":
        secs = max(0.0, min(float(args.get("seconds", 1.0)), 30.0))
        time.sleep(secs)
        return ToolResult(success=True, tool="wait", data={"seconds": secs})
    if st == "open_app":
        return OpenApplicationTool().execute(**args)
    if st == "open_url":
        return OpenUrlTool().execute(**args)
    if st == "browser_tab":
        return BrowserControlTool().execute(**args)
    if st == "open_file":
        return OpenFileTool().execute(**args)
    if st == "write_file":
        return WriteTextFileTool().execute(**args)
    if st == "type":
        return KeyboardTypeTool().execute(**args)
    if st == "key":
        return KeyboardPressKeyTool().execute(**args)
    if st == "hotkey":
        return KeyboardHotkeyTool().execute(**args)
    if st == "click":
        return MouseClickTool().execute(**args)
    if st == "media":
        return MediaControlTool().execute(**args)
    if st == "window":
        return WindowControlTool().execute(**args)
    if st == "clipboard_write":
        return ClipboardTool().execute(action="write", text=str(args.get("text", "")))
    if st == "read_browser":
        return ReadBrowserScreenTool().execute(**args)
    return ToolResult(success=False, tool=st, error=f"Unsupported step type: {st}")


def run_workflow_steps(
    steps: List[Dict[str, Any]],
    *,
    executor: Callable[[Dict[str, Any]], ToolResult] = _default_step_executor,
    stop_on_error: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute a UiPath-style ordered sequence with per-step retries, delays, and trace."""
    trace: List[Dict[str, Any]] = []
    succeeded = 0
    failed = 0
    started = time.monotonic()

    for idx, step in enumerate(steps, start=1):
        st = str(step.get("type", "")).strip().lower()
        label = str(step.get("label") or st)
        retries = max(0, min(int(step.get("retries", 0) or 0), 3))
        delay_ms = max(0, min(int(step.get("delay_ms", 0) or 0), 5000))
        step_stop = bool(step.get("stop_on_error", stop_on_error))

        if dry_run:
            trace.append({"step": idx, "type": st, "label": label, "status": "dry_run", "attempts": 0})
            succeeded += 1
            continue

        last_res: Optional[ToolResult] = None
        attempts = 0
        for attempt in range(retries + 1):
            attempts = attempt + 1
            last_res = executor(step)
            if last_res.success:
                break
            if attempt < retries:
                time.sleep(0.25)

        ok = bool(last_res and last_res.success)
        if ok:
            succeeded += 1
        else:
            failed += 1

        trace.append({
            "step": idx,
            "type": st,
            "label": label,
            "status": "ok" if ok else "failed",
            "attempts": attempts,
            "error": None if ok else (last_res.error if last_res else "unknown error"),
        })

        if delay_ms > 0 and idx < len(steps):
            time.sleep(delay_ms / 1000.0)
        if not ok and step_stop:
            break

    elapsed_ms = int((time.monotonic() - started) * 1000)
    return {
        "success": failed == 0,
        "completed_steps": succeeded,
        "failed_steps": failed,
        "total_steps": len(steps),
        "dry_run": dry_run,
        "elapsed_ms": elapsed_ms,
        "trace": trace,
    }


class AutomationWorkflowTool(ToolInterface):
    """UiPath-style task automation runner: save, list, delete, or run multi-step workflows."""

    def __init__(self, store: Optional[WorkflowAutomationStore] = None, executor: Optional[Callable[[Dict[str, Any]], ToolResult]] = None) -> None:
        self._store = store
        self._executor = executor

    def _get_store(self) -> WorkflowAutomationStore:
        if self._store is None:
            self._store = WorkflowAutomationStore()
        return self._store

    @property
    def name(self) -> str:
        return "automation_workflow"

    @property
    def description(self) -> str:
        return (
            "UiPath-style multi-step automation runner. Actions: 'save', 'list', 'delete', or 'run' "
            "(either a saved workflow by name or inline 'steps'). Supports retries, delays, and dry_run."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["save", "list", "delete", "run"]},
                "name": {"type": "string", "description": "Workflow name."},
                "description": {"type": "string", "description": "Optional workflow description."},
                "steps": {
                    "type": "array",
                    "description": "Ordered step objects: {type, args/fields, retries, delay_ms, label}.",
                    "items": {"type": "object"},
                },
                "stop_on_error": {"type": "boolean", "description": "Stop sequence on first failure (default true)."},
                "dry_run": {"type": "boolean", "description": "Validate and preview steps without executing."},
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
        if action not in ("save", "list", "delete", "run"):
            return False
        if action == "save":
            return isinstance(args.get("name"), str) and bool(args["name"].strip()) and _validate_steps(args.get("steps")) is None
        if action == "delete":
            return isinstance(args.get("name"), str) and bool(args["name"].strip())
        if action == "run":
            has_name = isinstance(args.get("name"), str) and bool(args["name"].strip())
            has_steps = args.get("steps") is not None
            if not has_name and not has_steps:
                return False
            if has_steps and _validate_steps(args.get("steps")) is not None:
                return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid automation_workflow arguments.")

        action = str(kwargs["action"]).strip().lower()
        store = self._get_store()

        if action == "list":
            items = store.list_all()
            return ToolResult(success=True, tool=self.name, data={"workflows": items, "count": len(items)})

        if action == "save":
            saved = store.save(
                str(kwargs["name"]),
                list(kwargs["steps"]),
                str(kwargs.get("description") or ""),
            )
            return ToolResult(success=True, tool=self.name, data={"saved": True, "workflow": saved})

        if action == "delete":
            deleted = store.delete(str(kwargs["name"]))
            return ToolResult(
                success=deleted,
                tool=self.name,
                data={"deleted": deleted, "name": str(kwargs["name"]).strip().lower()},
                error=None if deleted else f"Workflow '{kwargs['name']}' not found.",
            )

        # action == "run"
        steps = kwargs.get("steps")
        wf_name = str(kwargs.get("name") or "").strip()
        if steps is None:
            found = store.get(wf_name)
            if not found:
                return ToolResult(success=False, tool=self.name, error=f"Workflow '{wf_name}' not found.")
            steps = found["steps"]
        err = _validate_steps(steps)
        if err:
            return ToolResult(success=False, tool=self.name, error=err)

        report = run_workflow_steps(
            steps,
            executor=self._executor or _default_step_executor,
            stop_on_error=bool(kwargs.get("stop_on_error", True)),
            dry_run=bool(kwargs.get("dry_run", False)),
        )
        if wf_name:
            report["name"] = wf_name
        return ToolResult(
            success=report["success"],
            tool=self.name,
            data=report,
            error=None if report["success"] else f"Workflow stopped with {report['failed_steps']} failed step(s).",
        )
