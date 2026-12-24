from __future__ import annotations

import csv
import io
import logging
import platform
import subprocess
from typing import Any, Dict, List, Optional

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.desktop_status")

# Strict allowlist of applications to check for running status
DESKTOP_ALLOWLIST_PROCESSES: Dict[str, List[str]] = {
    "calculator": ["calc.exe", "calculator.exe", "calculatorapp.exe", "gnome-calculator", "kcalc"],
    "calc": ["calc.exe", "calculator.exe", "gnome-calculator", "kcalc"],
    "notepad": ["notepad.exe", "gedit", "kate", "mousepad"],
    "text editor": ["notepad.exe", "gedit", "kate"],
    "editor": ["notepad.exe", "gedit", "kate"],
    "paint": ["mspaint.exe", "pbrush.exe", "kolourpaint", "gimp"],
    "mspaint": ["mspaint.exe", "pbrush.exe"],
    "file explorer": ["explorer.exe", "nautilus", "dolphin", "thunar"],
    "file_explorer": ["explorer.exe", "nautilus", "dolphin", "thunar"],
    "explorer": ["explorer.exe", "nautilus", "dolphin", "thunar"],
    "settings": ["systemsettings.exe", "systemsettingsbroker.exe", "gnome-control-center"],
    "system settings": ["systemsettings.exe", "systemsettingsbroker.exe"],
    "task manager": ["taskmgr.exe", "gnome-system-monitor", "ksysguard", "htop"],
    "task_manager": ["taskmgr.exe", "gnome-system-monitor", "ksysguard", "htop"],
    "taskmgr": ["taskmgr.exe"],
    "terminal": ["windowsterminal.exe", "wt.exe", "cmd.exe", "conhost.exe", "gnome-terminal", "konsole", "xterm"],
    "windows terminal": ["windowsterminal.exe", "wt.exe"],
    "console": ["windowsterminal.exe", "wt.exe", "cmd.exe", "conhost.exe"],
    "browser": ["msedge.exe", "chrome.exe", "firefox.exe", "brave.exe", "opera.exe", "google-chrome", "firefox", "chromium"],
    "edge": ["msedge.exe"],
    "chrome": ["chrome.exe", "google-chrome"],
    "firefox": ["firefox.exe", "firefox"],
}


def _get_running_process_names() -> set[str]:
    """Retrieve running process names safely using standard system utilities without shell execution."""
    system = platform.system().lower()
    running_names = set()

    if system == "windows":
        try:
            # tasklist /fo csv is safe standard Windows utility
            out = subprocess.check_output(
                ["tasklist", "/fo", "csv", "/nh"],
                shell=False,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
            reader = csv.reader(io.StringIO(out))
            for row in reader:
                if row:
                    image_name = row[0].strip().lower()
                    if image_name:
                        running_names.add(image_name)
        except Exception as exc:
            logger.warning("Failed to query tasklist: %s", exc)
    elif system == "linux":
        try:
            out = subprocess.check_output(
                ["ps", "-A", "-o", "comm="],
                shell=False,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
            for line in out.splitlines():
                proc = line.strip().lower()
                if proc:
                    running_names.add(proc)
        except Exception as exc:
            logger.warning("Failed to query ps on Linux: %s", exc)

    return running_names


class DesktopStatusTool(ToolInterface):
    """Safely report desktop operating system status and currently running allowlisted applications."""

    @property
    def name(self) -> str:
        return "desktop_status"

    @property
    def description(self) -> str:
        return (
            "Check the desktop state and whether specific allowlisted applications are currently running. "
            "Use for queries like 'Is Notepad running?', 'Is Calculator open?', or 'What applications are running?'."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "application": {
                    "type": "string",
                    "description": "Optional specific application name to check (e.g. 'notepad', 'calculator', 'paint', 'terminal')",
                    "enum": list(DESKTOP_ALLOWLIST_PROCESSES.keys()),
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
        # Reject unexpected additional arguments (additionalProperties: False)
        for key in args.keys():
            if key != "application":
                return False
        app = args.get("application")
        if app is not None:
            if not isinstance(app, str) or not app.strip():
                return False
            normalized = app.strip().lower()
            if normalized not in DESKTOP_ALLOWLIST_PROCESSES:
                return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        raw_app = kwargs.get("application")
        running_processes = _get_running_process_names()
        system_name = platform.system()

        # 1. Single Application Query
        if raw_app is not None and isinstance(raw_app, str):
            normalized = raw_app.strip().lower()
            if normalized not in DESKTOP_ALLOWLIST_PROCESSES:
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error=f"Application '{raw_app}' is not in the allowlist. Allowed: {sorted(DESKTOP_ALLOWLIST_PROCESSES.keys())}",
                )

            targets = DESKTOP_ALLOWLIST_PROCESSES[normalized]
            is_running = any(t.lower() in running_processes for t in targets)
            display_name = normalized.replace("_", " ").title()

            return ToolResult(
                success=True,
                tool=self.name,
                data={
                    "os": system_name,
                    "application": normalized,
                    "display_name": display_name,
                    "is_running": is_running,
                },
            )

        # 2. General Query: Check all canonical allowlisted applications
        canonical_apps = [
            ("calculator", ["calc.exe", "calculator.exe", "gnome-calculator"]),
            ("notepad", ["notepad.exe", "gedit", "kate"]),
            ("paint", ["mspaint.exe", "pbrush.exe"]),
            ("file explorer", ["explorer.exe", "nautilus", "dolphin"]),
            ("settings", ["systemsettings.exe", "systemsettingsbroker.exe"]),
            ("task manager", ["taskmgr.exe", "gnome-system-monitor"]),
            ("terminal", ["windowsterminal.exe", "wt.exe", "cmd.exe"]),
            ("browser", ["msedge.exe", "chrome.exe", "firefox.exe"]),
        ]

        active_running_apps = []
        for app_name, targets in canonical_apps:
            if any(t.lower() in running_processes for t in targets):
                active_running_apps.append(app_name.title())

        return ToolResult(
            success=True,
            tool=self.name,
            data={
                "os": system_name,
                "running_applications": active_running_apps,
                "count": len(active_running_apps),
            },
        )
