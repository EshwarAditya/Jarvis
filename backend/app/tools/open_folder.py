from __future__ import annotations

import logging
import os
import platform
import subprocess
from typing import Any, Dict, List

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.open_folder")

# Common safe folder aliases mapped to standard user/system directories
SAFE_FOLDER_ALIASES: Dict[str, str] = {
    "downloads": "downloads",
    "download": "downloads",
    "documents": "documents",
    "docs": "documents",
    "desktop": "desktop",
    "pictures": "pictures",
    "photos": "pictures",
    "music": "music",
    "videos": "videos",
    "home": "home",
    "user": "home",
}


def _resolve_safe_path(target: str) -> str | None:
    """Resolve a target folder string to an existing normalized absolute path safely."""
    raw = (target or "").strip()
    if not raw:
        return None

    raw_lower = raw.lower()

    # 1. Check known safe aliases
    if raw_lower in SAFE_FOLDER_ALIASES:
        alias = SAFE_FOLDER_ALIASES[raw_lower]
        user_home = os.path.expanduser("~")
        if alias == "home":
            return user_home
        candidate = os.path.join(user_home, alias.title())
        if os.path.exists(candidate) and os.path.isdir(candidate):
            return os.path.abspath(candidate)
        # Check lower case folder name too
        candidate_lower = os.path.join(user_home, alias)
        if os.path.exists(candidate_lower) and os.path.isdir(candidate_lower):
            return os.path.abspath(candidate_lower)
        return user_home

    # 2. Normalize given path
    expanded = os.path.expanduser(raw)
    normalized = os.path.normpath(expanded)
    absolute = os.path.abspath(normalized)

    # Prevent invalid paths
    if not os.path.exists(absolute):
        return None

    if not os.path.isdir(absolute):
        return None

    return absolute


class OpenFolderTool(ToolInterface):
    """Safely open a folder in the operating system's default file manager."""

    @property
    def name(self) -> str:
        return "open_folder"

    @property
    def description(self) -> str:
        return (
            "Open a folder in the operating system's default file manager (e.g. File Explorer on Windows). "
            "Accepts safe folder aliases like 'downloads', 'documents', 'desktop', or valid directory paths."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["folder"],
            "properties": {
                "folder": {
                    "type": "string",
                    "description": "Folder name or path to open, e.g. 'Downloads', 'Documents', 'Desktop', or 'C:\\Users'",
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
        folder = args.get("folder")
        if not isinstance(folder, str) or not folder.strip():
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        raw_folder = kwargs.get("folder", "")
        if not isinstance(raw_folder, str) or not raw_folder.strip():
            return ToolResult(success=False, tool=self.name, error="Invalid folder path specified.")

        resolved = _resolve_safe_path(raw_folder)
        if not resolved:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Directory '{raw_folder}' does not exist or is not accessible.",
            )

        system = platform.system().lower()

        if system == "windows":
            system_root = os.environ.get("SystemRoot", r"C:\Windows")
            explorer_exe = os.path.join(system_root, "explorer.exe")
            exec_path = explorer_exe if os.path.exists(explorer_exe) else "explorer.exe"
            try:
                subprocess.Popen(
                    [exec_path, resolved],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                )
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"folder": resolved, "opened": True},
                )
            except Exception as exc:
                logger.warning("Failed to open folder on Windows: %s", exc)
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error=f"Could not open directory '{raw_folder}'.",
                )

        elif system == "linux":
            import shutil
            opener = "xdg-open" if shutil.which("xdg-open") else None
            if opener:
                try:
                    subprocess.Popen(
                        [opener, resolved],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        shell=False,
                    )
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"folder": resolved, "opened": True},
                    )
                except Exception as exc:
                    logger.warning("Failed to open folder on Linux: %s", exc)
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error=f"Could not open directory '{raw_folder}'.",
                    )
            return ToolResult(
                success=False,
                tool=self.name,
                error="No default file manager opener (xdg-open) found on this system.",
            )

        return ToolResult(
            success=False,
            tool=self.name,
            error=f"Opening folders is not supported on {platform.system()}.",
        )
