from __future__ import annotations

import csv
import io
import logging
import platform
import subprocess
from typing import Any, Dict, List, Optional

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.close_window")

CLOSE_APP_MAP: Dict[str, List[str]] = {
    "calculator": ["calculator", "calc", "calculatorapp"],
    "calc": ["calculator", "calc"],
    "notepad": ["notepad", "gedit", "kate", "mousepad"],
    "text editor": ["notepad", "gedit", "kate"],
    "editor": ["notepad", "gedit", "kate", "code"],
    "vs code": ["code", "visual studio code"],
    "vscode": ["code", "visual studio code"],
    "file explorer": ["explorer", "file explorer", "windows explorer", "nautilus", "dolphin", "thunar"],
    "explorer": ["explorer", "file explorer", "windows explorer", "nautilus", "dolphin", "thunar"],
    "browser": ["msedge", "chrome", "firefox", "brave", "opera"],
    "edge": ["msedge", "edge", "microsoft edge"],
    "chrome": ["chrome", "google chrome"],
    "firefox": ["firefox", "mozilla firefox"],
    "spotify": ["spotify"],
    "terminal": ["cmd", "powershell", "windowsterminal", "wt", "bash", "gnome-terminal"],
}

PROTECTED_NAMES = {"titan", "titan assistant", "titan ai", "python", "uvicorn"}


class CloseWindowTool(ToolInterface):
    """Safely close a visible desktop window using graceful OS close signals (WM_CLOSE)."""

    @property
    def name(self) -> str:
        return "close_window"

    @property
    def description(self) -> str:
        return (
            "Safely close an open desktop application window (e.g. 'Chrome', 'Notepad', 'Calculator', 'this', 'current'). "
            "Sends a standard graceful close request (WM_CLOSE) without force-killing processes."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Application name, window title, or 'this'/'current' for active window.",
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        target = args.get("target")
        if not isinstance(target, str) or not target.strip():
            return False
        t_clean = target.strip().lower()
        # Reject shell commands or executable path injections
        if any(c in t_clean for c in [";", "&", "|", ">", "<", "`", "$", "taskkill", "kill", "rm ", "del "]):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        raw_target = kwargs.get("target", "")
        if not isinstance(raw_target, str) or not raw_target.strip():
            return ToolResult(success=False, tool=self.name, error="Invalid target window argument.")

        target = raw_target.strip()
        target_lower = target.lower()

        # TITAN Self-Protection
        if any(p in target_lower for p in PROTECTED_NAMES) and target_lower not in ("this", "current", "active", "it", "that"):
            return ToolResult(
                success=False,
                tool=self.name,
                error="That's TITAN. What other window would you like me to close?",
            )

        system = platform.system().lower()

        if system == "windows":
            try:
                import ctypes
                user32 = ctypes.windll.user32

                # 1. Check if target is 'this'/'current'/'active' foreground window
                if target_lower in ("this", "current", "active", "the current window", "this window", "it", "that"):
                    hwnd = user32.GetForegroundWindow()
                    if not hwnd:
                        return ToolResult(success=False, tool=self.name, error="No active window found to close.")

                    # Get window title
                    length = user32.GetWindowTextLengthW(hwnd)
                    buff = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buff, length + 1)
                    title = buff.value.strip()

                    # Protect TITAN
                    if any(p in title.lower() for p in PROTECTED_NAMES):
                        return ToolResult(
                            success=False,
                            tool=self.name,
                            error="That's TITAN. What other window would you like me to close?",
                        )

                    WM_CLOSE = 0x0010
                    user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"target": title or "active window", "closed": True},
                    )

                # 2. Discover running visible windows via EnumWindows
                windows: List[Dict[str, Any]] = []

                def enum_windows_callback(hwnd, extra):
                    if user32.IsWindowVisible(hwnd):
                        length = user32.GetWindowTextLengthW(hwnd)
                        if length > 0:
                            buff = ctypes.create_unicode_buffer(length + 1)
                            user32.GetWindowTextW(hwnd, buff, length + 1)
                            t = buff.value.strip()
                            if t and t != "N/A":
                                windows.append({"hwnd": hwnd, "title": t})
                    return True

                EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
                user32.EnumWindows(EnumWindowsProc(enum_windows_callback), 0)

                # Filter windows against keywords
                keywords = CLOSE_APP_MAP.get(target_lower, [target_lower])
                matches = []
                for w in windows:
                    w_title_lower = w["title"].lower()
                    if any(p in w_title_lower for p in PROTECTED_NAMES):
                        continue
                    if any(kw in w_title_lower for kw in keywords):
                        matches.append(w)

                if not matches:
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error=f"No open window found matching '{target}'.",
                    )

                if len(matches) > 1:
                    titles = [m["title"] for m in matches[:3]]
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error=f"I found {len(matches)} matching windows ({', '.join(titles)}). Which one should I close?",
                    )

                # Exactly one match -> Send WM_CLOSE
                selected = matches[0]
                WM_CLOSE = 0x0010
                user32.PostMessageW(selected["hwnd"], WM_CLOSE, 0, 0)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"target": selected["title"], "closed": True},
                )

            except Exception as exc:
                logger.warning("Error closing window on Windows: %s", exc)
                return ToolResult(success=False, tool=self.name, error=f"Could not close '{target}'.")

        elif system == "linux":
            import shutil
            if shutil.which("wmctrl") is not None:
                keywords = CLOSE_APP_MAP.get(target_lower, [target_lower])
                for kw in keywords:
                    try:
                        res = subprocess.run(["wmctrl", "-c", kw], shell=False, timeout=5.0)
                        if res.returncode == 0:
                            return ToolResult(success=True, tool=self.name, data={"target": target, "closed": True})
                    except Exception:
                        continue
                return ToolResult(success=False, tool=self.name, error=f"No running window found for '{target}'.")
            return ToolResult(success=False, tool=self.name, error="Window close requires wmctrl on Linux.")

        return ToolResult(success=False, tool=self.name, error=f"Close window is not supported on {platform.system()}.")
