from __future__ import annotations

import csv
import io
import logging
import platform
import subprocess
from typing import Any, Dict, List

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.focus_window")

# Strict allowlist of applications that can be focused
FOCUS_ALLOWLIST: Dict[str, List[str]] = {
    "calculator": ["calculator", "calc", "calculatorapp"],
    "calc": ["calculator", "calc"],
    "notepad": ["notepad", "gedit", "kate", "mousepad"],
    "text editor": ["notepad", "gedit", "kate"],
    "editor": ["notepad", "gedit", "kate"],
    "file explorer": ["explorer", "file explorer", "windows explorer", "nautilus", "dolphin", "thunar"],
    "explorer": ["explorer", "file explorer", "windows explorer", "nautilus", "dolphin", "thunar"],
    "browser": ["msedge", "chrome", "firefox", "brave", "opera"],
    "edge": ["msedge", "edge", "microsoft edge"],
    "chrome": ["chrome", "google chrome"],
    "firefox": ["firefox", "mozilla firefox"],
}


class FocusWindowTool(ToolInterface):
    """Safely bring an allowlisted running application or window to the foreground."""

    @property
    def name(self) -> str:
        return "focus_window"

    @property
    def description(self) -> str:
        return (
            "Bring an allowlisted application or window to the foreground/focus. "
            "Use for requests like 'Bring Notepad to the front', 'Focus Calculator', or 'Switch to browser'."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["application"],
            "properties": {
                "application": {
                    "type": "string",
                    "description": "Allowlisted application name, e.g. 'notepad', 'calculator', 'file explorer', 'browser'",
                    "enum": list(FOCUS_ALLOWLIST.keys()),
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
        app = args.get("application")
        if not isinstance(app, str) or not app.strip():
            return False
        return app.strip().lower() in FOCUS_ALLOWLIST

    def execute(self, **kwargs) -> ToolResult:
        raw_app = kwargs.get("application", "")
        if not isinstance(raw_app, str):
            return ToolResult(success=False, tool=self.name, error="Invalid application argument.")

        normalized = raw_app.strip().lower()
        if normalized not in FOCUS_ALLOWLIST:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Application '{raw_app}' is not in the focus allowlist. Allowed: {sorted(FOCUS_ALLOWLIST.keys())}",
            )

        keywords = FOCUS_ALLOWLIST[normalized]
        system = platform.system().lower()

        if system == "windows":
            matched_hwnd = None
            matched_title = None

            # 1. Native EnumWindows search
            try:
                import ctypes
                user32 = ctypes.windll.user32

                EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

                def enum_focus_cb(hwnd, lParam):
                    nonlocal matched_hwnd, matched_title
                    if user32.IsWindowVisible(hwnd):
                        length = user32.GetWindowTextLengthW(hwnd)
                        if length > 0:
                            buff = ctypes.create_unicode_buffer(length + 1)
                            user32.GetWindowTextW(hwnd, buff, length + 1)
                            w_title = buff.value.strip()
                            for kw in keywords:
                                if kw in w_title.lower():
                                    matched_hwnd = hwnd
                                    matched_title = w_title
                                    return False
                    return True

                user32.EnumWindows(EnumWindowsProc(enum_focus_cb), 0)

                if matched_hwnd:
                    user32.ShowWindow(matched_hwnd, 9)  # SW_RESTORE
                    user32.SetForegroundWindow(matched_hwnd)
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"application": normalized, "window": matched_title, "focused": True},
                    )
            except Exception as e:
                logger.debug("Native FocusWindow fallback: %s", e)

            # Fallback to tasklist /v search
            try:
                out = subprocess.check_output(
                    ["tasklist", "/v", "/fo", "csv"],
                    shell=False,
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=45.0,
                )
                reader = csv.reader(io.StringIO(out))
                try:
                    headers = next(reader)
                except StopIteration:
                    headers = []

                matched_window = None
                for row in reader:
                    if len(row) >= 9:
                        image_name, pid, session_name, session_num, mem, status, user, cpu, title = row[:9]
                        clean_title = title.strip()
                        clean_image = image_name.strip().lower()
                        if clean_title and clean_title != "N/A":
                            for kw in keywords:
                                if kw in clean_title.lower() or kw in clean_image:
                                    matched_window = {"title": clean_title, "image": image_name.strip(), "pid": pid.strip()}
                                    break
                        if matched_window:
                            break

                if not matched_window:
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error=f"No running window found for '{raw_app}'.",
                    )

                # Attempt Win32 focus if available via ctypes
                try:
                    import ctypes
                    user32 = ctypes.windll.user32
                    hwnd = user32.FindWindowW(None, matched_window["title"])
                    if hwnd:
                        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
                        user32.SetForegroundWindow(hwnd)
                except Exception:
                    pass

                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"application": normalized, "window": matched_window["title"], "focused": True},
                )
            except Exception as exc:
                logger.warning("Failed to focus window on Windows: %s", exc)
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error=f"Could not focus '{raw_app}'.",
                )

        elif system == "linux":
            import shutil
            if shutil.which("wmctrl") is not None:
                for kw in keywords:
                    try:
                        res = subprocess.run(
                            ["wmctrl", "-a", kw],
                            shell=False,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5.0,
                        )
                        if res.returncode == 0:
                            return ToolResult(
                                success=True,
                                tool=self.name,
                                data={"application": normalized, "focused": True},
                            )
                    except Exception:
                        continue
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error=f"No running window found for '{raw_app}'.",
                )
            return ToolResult(
                success=False,
                tool=self.name,
                error="Window focusing requires wmctrl on Linux.",
            )

        return ToolResult(
            success=False,
            tool=self.name,
            error=f"Window focusing is not supported on {platform.system()}.",
        )
