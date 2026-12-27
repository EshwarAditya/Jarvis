from __future__ import annotations

import logging
import os
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from .interface import ToolInterface, ToolPermission, ToolResult
from .safety import redact_sensitive_data

logger = logging.getLogger("titan.tools.files")

_MAX_READ_CHARS = 16_000
_MAX_WRITE_CHARS = 50_000
_MAX_LIST_ITEMS = 100
_MAX_SEARCH_RESULTS = 50


def resolve_user_path(raw_path: str) -> Path:
    """Resolve user folder aliases (desktop, downloads, documents, etc.) or explicit paths."""
    cleaned = (raw_path or "").strip()
    home = Path.home()
    aliases = {
        "home": home,
        "user": home,
        "desktop": home / "Desktop",
        "downloads": home / "Downloads",
        "documents": home / "Documents",
        "docs": home / "Documents",
        "pictures": home / "Pictures",
        "photos": home / "Pictures",
        "music": home / "Music",
        "videos": home / "Videos",
    }
    low = cleaned.lower()
    if low in aliases:
        return aliases[low]
    return Path(cleaned).expanduser()


class ListFilesTool(ToolInterface):
    """List files and folders inside a directory (supports aliases like 'desktop', 'downloads')."""

    @property
    def name(self) -> str:
        return "list_files"

    @property
    def description(self) -> str:
        return "List files and folders inside a given directory path or alias (desktop, downloads, documents, etc.)."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path or alias (default: home)."},
                "limit": {"type": "integer", "minimum": 1, "maximum": _MAX_LIST_ITEMS},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        path = args.get("path")
        if path is not None and not isinstance(path, str):
            return False
        limit = args.get("limit")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= _MAX_LIST_ITEMS)):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid list_files arguments.")
        target = resolve_user_path(kwargs.get("path") or "home")
        limit = int(kwargs.get("limit") or 50)
        if not target.exists() or not target.is_dir():
            return ToolResult(success=False, tool=self.name, error=f"Directory not found: {target}")
        try:
            entries: List[Dict[str, Any]] = []
            for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if len(entries) >= limit:
                    break
                entries.append({
                    "name": item.name,
                    "path": str(item),
                    "type": "dir" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else None,
                })
            return ToolResult(
                success=True,
                tool=self.name,
                data={"directory": str(target), "entries": entries, "count": len(entries)},
            )
        except Exception as exc:
            logger.warning("list_files failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error=f"Could not list directory: {target}")


class OpenFileTool(ToolInterface):
    """Open any existing local file with its default Windows/desktop application (no shell)."""

    @property
    def name(self) -> str:
        return "open_file"

    @property
    def description(self) -> str:
        return "Open an existing local file with its default application (PDF, document, image, script, etc.)."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string", "description": "Path to the file to open."},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        return isinstance(args, dict) and isinstance(args.get("path"), str) and bool(args["path"].strip())

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid open_file arguments.")
        target = resolve_user_path(kwargs["path"])
        if not target.exists():
            return ToolResult(success=False, tool=self.name, error=f"File not found: {target}")
        try:
            if platform.system().lower() == "windows":
                os.startfile(str(target))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(target)], shell=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return ToolResult(success=True, tool=self.name, data={"path": str(target), "opened": True})
        except Exception as exc:
            logger.warning("open_file failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error=f"Could not open file: {target}")


class ReadTextFileTool(ToolInterface):
    """Read a UTF-8 text file (capped at 16,000 chars, sensitive patterns redacted)."""

    @property
    def name(self) -> str:
        return "read_text_file"

    @property
    def description(self) -> str:
        return "Read text content from a local file (auto-redacts detected secrets like API keys and passwords)."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string", "description": "Path to the text file."},
                "max_chars": {"type": "integer", "minimum": 100, "maximum": _MAX_READ_CHARS},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict) or not isinstance(args.get("path"), str) or not args["path"].strip():
            return False
        mc = args.get("max_chars")
        if mc is not None and (isinstance(mc, bool) or not isinstance(mc, int) or not (100 <= mc <= _MAX_READ_CHARS)):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid read_text_file arguments.")
        target = resolve_user_path(kwargs["path"])
        if not target.exists() or not target.is_file():
            return ToolResult(success=False, tool=self.name, error=f"File not found: {target}")
        max_chars = int(kwargs.get("max_chars") or 8000)
        try:
            raw = target.read_text(encoding="utf-8", errors="replace")
            truncated = len(raw) > max_chars
            safe = redact_sensitive_data(raw[:max_chars])
            return ToolResult(
                success=True,
                tool=self.name,
                data={"path": str(target), "content": safe, "truncated": truncated},
            )
        except Exception as exc:
            logger.warning("read_text_file failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error=f"Could not read file: {target}")


class WriteTextFileTool(ToolInterface):
    """Create or overwrite a UTF-8 text file (overwriting an existing file asks confirmation)."""

    @property
    def name(self) -> str:
        return "write_text_file"

    @property
    def description(self) -> str:
        return "Write or create a local UTF-8 text file. Overwriting an existing file requires confirmation."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["path", "content"],
            "properties": {
                "path": {"type": "string", "description": "Destination file path."},
                "content": {"type": "string", "description": "Text content to write (max 50,000 chars)."},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        path = args.get("path")
        content = args.get("content")
        return (
            isinstance(path, str) and bool(path.strip())
            and isinstance(content, str) and len(content) <= _MAX_WRITE_CHARS
        )

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid write_text_file arguments.")
        target = resolve_user_path(kwargs["path"])
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(kwargs["content"]), encoding="utf-8")
            return ToolResult(
                success=True,
                tool=self.name,
                data={"path": str(target), "bytes": len(str(kwargs["content"]).encode("utf-8"))},
            )
        except Exception as exc:
            logger.warning("write_text_file failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error=f"Could not write file: {target}")


class SearchFilesTool(ToolInterface):
    """Search for files by name substring inside a directory (bounded depth & count)."""

    @property
    def name(self) -> str:
        return "search_files"

    @property
    def description(self) -> str:
        return "Search for files or folders by name inside a directory (supports aliases like 'documents', 'downloads')."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {"type": "string", "description": "Case-insensitive filename substring."},
                "path": {"type": "string", "description": "Root folder or alias (default: home)."},
                "max_results": {"type": "integer", "minimum": 1, "maximum": _MAX_SEARCH_RESULTS},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict) or not isinstance(args.get("query"), str) or not args["query"].strip():
            return False
        path = args.get("path")
        if path is not None and not isinstance(path, str):
            return False
        mr = args.get("max_results")
        if mr is not None and (isinstance(mr, bool) or not isinstance(mr, int) or not (1 <= mr <= _MAX_SEARCH_RESULTS)):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid search_files arguments.")
        needle = kwargs["query"].strip().lower()
        root = resolve_user_path(kwargs.get("path") or "home")
        max_results = int(kwargs.get("max_results") or 20)
        if not root.exists() or not root.is_dir():
            return ToolResult(success=False, tool=self.name, error=f"Directory not found: {root}")
        matches: List[Dict[str, str]] = []
        skip_dirs = {".git", "node_modules", ".venv", "__pycache__", "AppData"}
        root_depth = len(root.parts)
        try:
            for dirpath, dirnames, filenames in os.walk(root):
                cur_depth = len(Path(dirpath).parts) - root_depth
                if cur_depth >= 4:
                    dirnames[:] = []
                else:
                    dirnames[:] = [d for d in dirnames if d not in skip_dirs]
                for name in filenames + dirnames:
                    if needle in name.lower():
                        full = Path(dirpath) / name
                        matches.append({
                            "name": name,
                            "path": str(full),
                            "type": "dir" if full.is_dir() else "file",
                        })
                        if len(matches) >= max_results:
                            return ToolResult(
                                success=True,
                                tool=self.name,
                                data={"root": str(root), "query": needle, "matches": matches, "count": len(matches)},
                            )
            return ToolResult(
                success=True,
                tool=self.name,
                data={"root": str(root), "query": needle, "matches": matches, "count": len(matches)},
            )
        except Exception as exc:
            logger.warning("search_files failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error=f"File search failed in {root}")
