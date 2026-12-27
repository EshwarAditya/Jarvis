from __future__ import annotations

import logging
import os
import platform
from datetime import datetime
from typing import Any, Dict

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.system_info")


def _get_battery_info() -> Dict[str, Any]:
    if platform.system().lower() != "windows":
        return {"available": False}
    try:
        import ctypes
        from ctypes import wintypes

        class _SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", wintypes.BYTE),
                ("BatteryFlag", wintypes.BYTE),
                ("BatteryLifePercent", wintypes.BYTE),
                ("SystemStatusFlag", wintypes.BYTE),
                ("BatteryLifeTime", wintypes.DWORD),
                ("BatteryFullLifeTime", wintypes.DWORD),
            ]

        status = _SYSTEM_POWER_STATUS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return {"available": False}
        pct = int(status.BatteryLifePercent)
        if pct > 100:
            return {"available": False, "charging": status.ACLineStatus == 1}
        return {
            "available": True,
            "percent": pct,
            "charging": status.ACLineStatus == 1,
        }
    except Exception:
        return {"available": False}


def _get_screen_and_active_window() -> Dict[str, Any]:
    if platform.system().lower() != "windows":
        return {}
    try:
        import ctypes
        user32 = ctypes.windll.user32
        width = int(user32.GetSystemMetrics(0))
        height = int(user32.GetSystemMetrics(1))
        hwnd = user32.GetForegroundWindow()
        title = ""
        if hwnd:
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value.strip()
        return {"screen_width": width, "screen_height": height, "active_window": title or None}
    except Exception:
        return {}


class SystemInfoTool(ToolInterface):
    """Report basic system status: OS, CPU count, battery %, screen resolution, active window, and local time."""

    @property
    def name(self) -> str:
        return "system_info"

    @property
    def description(self) -> str:
        return (
            "Return current PC/laptop status including OS version, CPU core count, battery percentage "
            "and charging status, screen resolution, active foreground window, and local time."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        return isinstance(args, dict)

    def execute(self, **kwargs) -> ToolResult:
        try:
            data: Dict[str, Any] = {
                "os": f"{platform.system()} {platform.release()}",
                "architecture": platform.machine(),
                "cpu_count": os.cpu_count(),
                "local_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "battery": _get_battery_info(),
            }
            data.update(_get_screen_and_active_window())
            return ToolResult(success=True, tool=self.name, data=data)
        except Exception as exc:
            logger.warning("system_info failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Could not retrieve system info.")
