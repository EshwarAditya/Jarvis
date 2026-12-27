"""Self-diagnostic health checker inspired by JARVIS-master `doctor.py` (never prints secrets)."""
from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

from .interface import ToolInterface, ToolPermission, ToolResult


def run_doctor(project_root: Path | None = None) -> Dict[str, Any]:
    root = project_root or Path(__file__).resolve().parents[3]
    checks: List[Dict[str, Any]] = []

    def _add(name: str, ok: bool, detail: str, level: str = "ok") -> None:
        checks.append({"name": name, "ok": ok, "status": "ok" if ok else level, "detail": detail})

    # 1. Python version
    py_ok = sys.version_info >= (3, 11)
    _add("python_version", py_ok, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}", "error")

    # 2. Required & optional packages
    for pkg in ("fastapi", "uvicorn", "httpx", "pydantic"):
        present = importlib.util.find_spec(pkg) is not None
        _add(f"pkg:{pkg}", present, "installed" if present else "missing", "error")
    for pkg in ("PIL", "pycaw", "comtypes", "wmi"):
        present = importlib.util.find_spec(pkg) is not None
        _add(f"opt:{pkg}", present, "installed" if present else "not installed (fallback active)", "warn")

    # 3. Disk space
    try:
        usage = shutil.disk_usage(root)
        free_gb = round(usage.free / (1024 ** 3), 2)
        _add("disk_space", free_gb >= 1.0, f"{free_gb} GB free", "warn")
    except Exception as exc:
        _add("disk_space", False, str(exc), "warn")

    # 4. .env presence & key booleans (NEVER reads/prints secret values)
    env_file = root / ".env"
    has_or = bool(os.getenv("OPENROUTER_API_KEY"))
    if env_file.exists() and not has_or:
        try:
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("OPENROUTER_API_KEY=") and len(line.split("=", 1)[1].strip()) > 5:
                    has_or = True
                    break
        except Exception:
            pass
    _add("env_file", env_file.exists(), "present" if env_file.exists() else "missing", "warn")
    _add("openrouter_key_configured", has_or, "configured" if has_or else "not set", "warn")

    # 5. Platform info
    _add("platform", True, f"{platform.system()} {platform.release()} ({platform.machine()})")

    errors = sum(1 for c in checks if not c["ok"] and c["status"] == "error")
    warnings = sum(1 for c in checks if not c["ok"] and c["status"] == "warn")
    return {
        "healthy": errors == 0,
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }


class DoctorTool(ToolInterface):
    """Run a self-diagnostic health check across Python, packages, disk space, and configuration."""

    @property
    def name(self) -> str:
        return "doctor"

    @property
    def description(self) -> str:
        return "Run a self-diagnostic health check (Python, packages, disk space, .env readiness; never exposes secrets)."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}, "additionalProperties": False}

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        return isinstance(args, dict)

    def execute(self, **kwargs) -> ToolResult:
        return ToolResult(success=True, tool=self.name, data=run_doctor())
