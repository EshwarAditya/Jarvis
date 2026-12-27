from __future__ import annotations

import logging
import os
import platform
from typing import Any, Dict, List

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.window_control")

# Win32 ShowWindow commands
_SW_MINIMIZE = 6
_SW_MAXIMIZE = 3
_SW_RESTORE = 9
_VALID_ACTIONS = ("minimize", "maximize", "restore", "show_desktop")


def _send_win_d() -> bool:
    import ctypes
    user32 = ctypes.windll.user32
    vk_win, vk_d, keyup = 0x5B, 0x44, 0x0002
    user32.keybd_event(vk_win, 0, 0, 0)
    user32.keybd_event(vk_d, 0, 0, 0)
    user32.keybd_event(vk_d, 0, keyup, 0)
    user32.keybd_event(vk_win, 0, keyup, 0)
    return True


def _win32_find_window(target: str) -> tuple[int, str] | None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    needle = target.strip().lower()
    if needle in ("this", "current", "active", ""):
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return int(hwnd), buf.value.strip()

    matches: List[tuple[int, str]] = []
    enum_proc_t = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title and needle in title.lower():
            matches.append((int(hwnd), title))
        return True

    user32.EnumWindows(enum_proc_t(_cb), 0)
    return matches[0] if matches else None


class WindowControlTool(ToolInterface):
    """Minimize, maximize, or restore a window, or toggle Show Desktop (Win+D)."""

    @property
    def name(self) -> str:
        return "window_control"

    @property
    def description(self) -> str:
        return (
            "Control window state on Windows: 'minimize', 'maximize', 'restore' a target window "
            "(or 'current' for active window), or 'show_desktop' to minimize/restore all windows."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(_VALID_ACTIONS),
                    "description": "Window action to perform.",
                },
                "target": {
                    "type": "string",
                    "description": "Window title substring, or 'current' for the active foreground window.",
                },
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
        if action not in _VALID_ACTIONS:
            return False
        target = args.get("target")
        if target is not None and not isinstance(target, str):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid window_control arguments.")
        action = str(kwargs["action"]).strip().lower()
        target = str(kwargs.get("target") or "current").strip()

        if platform.system().lower() != "windows":
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": action, "target": target, "simulated": True},
            )

        try:
            if action == "show_desktop":
                _send_win_d()
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"action": "show_desktop", "target": "desktop"},
                )

            found = _win32_find_window(target)
            if not found:
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error=f"No visible window matching '{target}' was found.",
                )
            hwnd, title = found
            import ctypes
            sw_cmd = {
                "minimize": _SW_MINIMIZE,
                "maximize": _SW_MAXIMIZE,
                "restore": _SW_RESTORE,
            }[action]
            ctypes.windll.user32.ShowWindow(hwnd, sw_cmd)
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": action, "target": title, "hwnd": hwnd},
            )
        except Exception as exc:
            logger.warning("window_control failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Failed to change window state.")
