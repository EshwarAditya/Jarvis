from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Any, Dict, List

from .interface import ToolInterface, ToolPermission, ToolResult


# Allowlisted applications: normalized name -> command(s) to try
# No shell=True, no arbitrary command from model
APP_ALLOWLIST: Dict[str, List[str]] = {
    "calculator": ["calc", "gnome-calculator", "kcalc"],
    "calc": ["calc", "gnome-calculator", "kcalc"],
    "notepad": ["notepad", "gedit", "kate", "mousepad"],
    "text editor": ["notepad", "gedit", "kate"],
    "editor": ["notepad", "gedit", "kate"],
    "paint": ["mspaint", "kolourpaint", "gimp"],
    "mspaint": ["mspaint", "kolourpaint", "gimp"],
    "file explorer": ["explorer", "nautilus", "dolphin", "thunar"],
    "file_explorer": ["explorer", "nautilus", "dolphin", "thunar"],
    "explorer": ["explorer", "nautilus", "dolphin", "thunar"],
    "settings": ["ms-settings:", "gnome-control-center", "systemsettings"],
    "system settings": ["ms-settings:", "gnome-control-center", "systemsettings"],
    "task manager": ["taskmgr", "gnome-system-monitor", "ksysguard", "htop"],
    "task_manager": ["taskmgr", "gnome-system-monitor", "ksysguard", "htop"],
    "taskmgr": ["taskmgr", "gnome-system-monitor", "ksysguard", "htop"],
    "browser": ["msedge", "chrome", "firefox", "brave", "opera", "google-chrome", "firefox-esr", "chromium"],
    "edge": ["msedge"],
    "chrome": ["chrome", "google-chrome"],
    "firefox": ["firefox", "firefox-esr"],
    "terminal": ["wt", "cmd", "gnome-terminal", "konsole", "xterm"],
    "windows terminal": ["wt", "cmd"],
    "console": ["wt", "cmd", "gnome-terminal", "konsole"],
    "vscode": ["code"],
    "vs code": ["code"],
    "code": ["code"],
    "spotify": ["spotify"],
    "discord": ["discord"],
    "whatsapp": ["whatsapp"],
    "telegram": ["telegram"],
    "slack": ["slack"],
    "zoom": ["zoom"],
    "teams": ["ms-teams", "teams"],
    "notion": ["notion"],
    "vlc": ["vlc"],
    "obs": ["obs64", "obs"],
    "steam": ["steam"],
    "brave": ["brave"],
    "opera": ["opera"],
    "word": ["winword"],
    "excel": ["excel"],
    "powerpoint": ["powerpnt"],
    "outlook": ["outlook"],
}


def _resolve_windows_command(normalized: str) -> List[str]:
    """Resolve allowlisted Windows executable paths for common desktop applications."""
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    system32 = os.path.join(system_root, "System32")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    local_app_data = os.environ.get("LocalAppData", "")

    resolved: List[str] = []
    if normalized in ("calculator", "calc"):
        w = shutil.which("calc.exe") or shutil.which("calc")
        if w:
            resolved.append(w)
        s32 = os.path.join(system32, "calc.exe")
        if os.path.exists(s32) and s32 not in resolved:
            resolved.append(s32)
        for name in ("calc.exe", "calc"):
            if name not in resolved:
                resolved.append(name)
    elif normalized in ("notepad", "text editor", "editor"):
        w = shutil.which("notepad.exe") or shutil.which("notepad")
        if w:
            resolved.append(w)
        s32 = os.path.join(system32, "notepad.exe")
        if os.path.exists(s32) and s32 not in resolved:
            resolved.append(s32)
        win_path = os.path.join(system_root, "notepad.exe")
        if os.path.exists(win_path) and win_path not in resolved:
            resolved.append(win_path)
        for name in ("notepad.exe", "notepad"):
            if name not in resolved:
                resolved.append(name)
    elif normalized in ("paint", "mspaint"):
        w = shutil.which("mspaint.exe") or shutil.which("mspaint")
        if w:
            resolved.append(w)
        s32 = os.path.join(system32, "mspaint.exe")
        if os.path.exists(s32) and s32 not in resolved:
            resolved.append(s32)
        for name in ("mspaint.exe", "mspaint"):
            if name not in resolved:
                resolved.append(name)
    elif normalized in ("file explorer", "file_explorer", "explorer"):
        exp = os.path.join(system_root, "explorer.exe")
        if os.path.exists(exp):
            resolved.append(exp)
        w = shutil.which("explorer.exe") or shutil.which("explorer")
        if w and w not in resolved:
            resolved.append(w)
        for name in ("explorer.exe", "explorer"):
            if name not in resolved:
                resolved.append(name)
    elif normalized in ("settings", "system settings"):
        # Windows Settings app can be launched via explorer.exe ms-settings: or SystemSettings.exe
        s32_settings = os.path.join(system32, "SystemSettings.exe")
        if os.path.exists(s32_settings):
            resolved.append(s32_settings)
        w = shutil.which("SystemSettings.exe")
        if w and w not in resolved:
            resolved.append(w)
        # Fallback to control panel / explorer ms-settings: via explorer.exe
        exp = os.path.join(system_root, "explorer.exe")
        if os.path.exists(exp) and exp not in resolved:
            resolved.append(exp)
    elif normalized in ("task manager", "task_manager", "taskmgr"):
        s32_tm = os.path.join(system32, "Taskmgr.exe")
        if os.path.exists(s32_tm):
            resolved.append(s32_tm)
        w = shutil.which("taskmgr.exe") or shutil.which("taskmgr")
        if w and w not in resolved:
            resolved.append(w)
        for name in ("Taskmgr.exe", "taskmgr"):
            if name not in resolved:
                resolved.append(name)
    elif normalized in ("terminal", "windows terminal", "console"):
        # Windows Terminal (wt.exe) or conhost/cmd as fallback
        w_wt = shutil.which("wt.exe") or shutil.which("wt")
        if w_wt:
            resolved.append(w_wt)
        local_wt = os.path.join(local_app_data, "Microsoft", "WindowsApps", "wt.exe") if local_app_data else ""
        if local_wt and os.path.exists(local_wt) and local_wt not in resolved:
            resolved.append(local_wt)
        s32_cmd = os.path.join(system32, "cmd.exe")
        if os.path.exists(s32_cmd) and s32_cmd not in resolved:
            resolved.append(s32_cmd)
        for name in ("wt.exe", "cmd.exe"):
            if name not in resolved:
                resolved.append(name)
    elif normalized in ("browser", "edge", "chrome", "firefox"):
        # Browser paths
        browser_candidates = [
            # Edge
            os.path.join(program_files_x86, "Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join(program_files, "Microsoft", "Edge", "Application", "msedge.exe"),
            # Chrome
            os.path.join(program_files, "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(program_files_x86, "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(local_app_data, "Google", "Chrome", "Application", "chrome.exe") if local_app_data else "",
            # Firefox
            os.path.join(program_files, "Mozilla Firefox", "firefox.exe"),
            os.path.join(program_files_x86, "Mozilla Firefox", "firefox.exe"),
        ]
        for path in browser_candidates:
            if path and os.path.exists(path) and path not in resolved:
                resolved.append(path)
        for b_name in ("msedge.exe", "chrome.exe", "firefox.exe", "msedge", "chrome", "firefox"):
            w = shutil.which(b_name)
            if w and w not in resolved:
                resolved.append(w)
            if b_name not in resolved:
                resolved.append(b_name)
    elif normalized in APP_ALLOWLIST:
        for exe in APP_ALLOWLIST[normalized]:
            w = shutil.which(exe) or shutil.which(f"{exe}.exe")
            if w and w not in resolved:
                resolved.append(w)
            # Check Windows App Paths registry for installed apps (Word, Excel, VS Code, etc.)
            try:
                import winreg
                for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                    for suffix in (exe, f"{exe}.exe"):
                        try:
                            with winreg.OpenKey(hive, rf"Software\Microsoft\Windows\CurrentVersion\App Paths\{suffix}") as k:
                                val, _ = winreg.QueryValueEx(k, None)
                                if val and val not in resolved:
                                    resolved.append(str(val))
                        except OSError:
                            pass
            except Exception:
                pass
            if exe not in resolved:
                resolved.append(exe)
    return resolved


class OpenApplicationTool(ToolInterface):
    """Safely open a common desktop application where detectable."""

    @property
    def name(self) -> str:
        return "open_application"

    @property
    def description(self) -> str:
        return (
            "Open a common desktop application where safely detectable. "
            "Use for requests like 'Open Calculator' or 'Open Notepad'. "
            "Only allowlisted applications are permitted."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["application"],
            "properties": {
                "application": {
                    "type": "string",
                    "description": "Application name, e.g. 'Calculator', 'Notepad', 'File Explorer', 'Browser'",
                    "enum": list(APP_ALLOWLIST.keys()),
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        app = args.get("application")
        if not isinstance(app, str) or not app.strip():
            return False
        normalized = app.strip().lower()
        return normalized in APP_ALLOWLIST

    def execute(self, **kwargs) -> ToolResult:
        raw = kwargs.get("application", "")
        if not isinstance(raw, str):
            return ToolResult(success=False, tool=self.name, error="Invalid application type.")
        normalized = raw.strip().lower()
        if normalized not in APP_ALLOWLIST:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Application '{raw}' is not in the allowlist. Allowed: {sorted(APP_ALLOWLIST.keys())}",
            )

        system = platform.system().lower()

        if system == "windows":
            win_candidates = _resolve_windows_command(normalized)
            for cmd in win_candidates:
                try:
                    subprocess.Popen([cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=False)  # nosec - allowlisted
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"application": normalized, "command": cmd, "opened": True},
                    )
                except (FileNotFoundError, OSError):
                    continue
                except Exception as exc:
                    # Don't expose stack trace, just clean error
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error=f"Failed to open '{raw}': {exc}",
                    )
        else:
            candidates = APP_ALLOWLIST[normalized]
            for cmd in candidates:
                try:
                    if shutil.which(cmd) is None:
                        continue
                    subprocess.Popen([cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=False)  # nosec - allowlisted
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"application": normalized, "command": cmd, "opened": True},
                    )
                except FileNotFoundError:
                    continue
                except Exception as exc:
                    # Don't expose stack trace, just clean error
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error=f"Failed to open '{raw}': {exc}",
                    )

        return ToolResult(
            success=False,
            tool=self.name,
            error=f"Could not open '{raw}'. Application not found or not available on this system.",
        )
