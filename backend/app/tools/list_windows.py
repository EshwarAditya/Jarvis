from __future__ import annotations

import csv
import io
import logging
import platform
import subprocess
from typing import Any, Dict, List

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.list_windows")


class ListWindowsTool(ToolInterface):
    """Safely report currently visible/running application windows where supported."""

    @property
    def name(self) -> str:
        return "list_windows"

    @property
    def description(self) -> str:
        return (
            "List currently running application windows. "
            "Use for discovery or when the user asks what applications or windows are open."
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
        system = platform.system().lower()

        if system == "windows":
            try:
                # 1. First try fast native Win32 EnumWindows via ctypes (no subprocess overhead, cannot timeout)
                import ctypes
                user32 = ctypes.windll.user32

                windows: List[Dict[str, str]] = []
                seen_titles = set()

                EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

                def enum_callback(hwnd, lParam):
                    if user32.IsWindowVisible(hwnd):
                        length = user32.GetWindowTextLengthW(hwnd)
                        if length > 0:
                            buff = ctypes.create_unicode_buffer(length + 1)
                            user32.GetWindowTextW(hwnd, buff, length + 1)
                            clean_title = buff.value.strip()
                            if clean_title and clean_title not in seen_titles:
                                # Get Process ID
                                pid = ctypes.c_ulong()
                                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                                seen_titles.add(clean_title)
                                windows.append({
                                    "title": clean_title,
                                    "pid": str(pid.value),
                                })
                    return True

                user32.EnumWindows(EnumWindowsProc(enum_callback), 0)

                if windows:
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"windows": windows, "count": len(windows)},
                    )
            except Exception as e:
                logger.debug("Native EnumWindows discovery fallback: %s", e)

            # Fallback to tasklist /v /fo csv with appropriate Windows timeout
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

                windows: List[Dict[str, str]] = []
                seen_titles = set()
                for row in reader:
                    if len(row) >= 9:
                        image_name, pid, session_name, session_num, mem, status, user, cpu, title = row[:9]
                        clean_title = title.strip()
                        if clean_title and clean_title != "N/A" and clean_title not in seen_titles:
                            seen_titles.add(clean_title)
                            windows.append({
                                "title": clean_title,
                                "image": image_name.strip(),
                                "pid": pid.strip(),
                            })

                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"windows": windows, "count": len(windows)},
                )
            except Exception as exc:
                logger.warning("Failed to list windows on Windows: %s", exc)
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error="WINDOW_DISCOVERY_UNAVAILABLE: Unable to retrieve window list on this system.",
                )

        elif system == "linux":
            try:
                import shutil
                if shutil.which("wmctrl") is not None:
                    out = subprocess.check_output(
                        ["wmctrl", "-l"],
                        shell=False,
                        text=True,
                        stderr=subprocess.DEVNULL,
                        timeout=5.0,
                    )
                    windows = []
                    for line in out.splitlines():
                        parts = line.split(None, 3)
                        if len(parts) >= 4:
                            windows.append({"title": parts[3].strip(), "id": parts[0]})
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"windows": windows, "count": len(windows)},
                    )
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"windows": [], "count": 0, "note": "Window listing requires wmctrl on Linux."},
                )
            except Exception as exc:
                logger.warning("Failed to list windows on Linux: %s", exc)
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error="Unable to retrieve window list on this system.",
                )

        return ToolResult(
            success=False,
            tool=self.name,
            error=f"Window discovery is not supported on {platform.system()}.",
        )
