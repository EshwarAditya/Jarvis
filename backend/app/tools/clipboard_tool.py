from __future__ import annotations

import logging
import platform
from typing import Any, Dict

from .interface import ToolInterface, ToolPermission, ToolResult
from .safety import redact_sensitive_data

logger = logging.getLogger("titan.tools.clipboard")

_MAX_CLIPBOARD_CHARS = 4000
_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002


def _read_clipboard_windows() -> str:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]

    if not user32.OpenClipboard(None):
        raise RuntimeError("Could not open clipboard.")
    try:
        handle = user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return ""
        try:
            return ctypes.wstring_at(ptr) or ""
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def _write_clipboard_windows(text: str) -> None:
    import ctypes
    from ctypes import wintypes

    data = (text + "\x00").encode("utf-16-le")
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE

    if not user32.OpenClipboard(None):
        raise RuntimeError("Could not open clipboard.")
    try:
        user32.EmptyClipboard()
        h_mem = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
        if not h_mem:
            raise RuntimeError("GlobalAlloc failed.")
        ptr = kernel32.GlobalLock(h_mem)
        if not ptr:
            raise RuntimeError("GlobalLock failed.")
        try:
            ctypes.memmove(ptr, data, len(data))
        finally:
            kernel32.GlobalUnlock(h_mem)
        if not user32.SetClipboardData(_CF_UNICODETEXT, h_mem):
            raise RuntimeError("SetClipboardData failed.")
    finally:
        user32.CloseClipboard()


class ClipboardTool(ToolInterface):
    """Read (redacted) or write plain Unicode text on the system clipboard."""

    @property
    def name(self) -> str:
        return "clipboard"

    @property
    def description(self) -> str:
        return (
            "Read or write plain text on the Windows clipboard. "
            "Sensitive secrets (API keys, passwords, card numbers) are automatically redacted on read."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "write"],
                    "description": "'read' returns clipboard text (redacted); 'write' copies text to clipboard.",
                },
                "text": {
                    "type": "string",
                    "description": "Text to copy to clipboard when action is 'write' (max 4000 chars).",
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
        if action not in ("read", "write"):
            return False
        if action == "write":
            text = args.get("text")
            if not isinstance(text, str) or len(text) > _MAX_CLIPBOARD_CHARS:
                return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid clipboard arguments.")
        action = str(kwargs["action"]).strip().lower()

        if platform.system().lower() != "windows":
            return ToolResult(
                success=False,
                tool=self.name,
                error="Clipboard tool is only supported natively on Windows.",
            )

        try:
            if action == "read":
                raw = _read_clipboard_windows()
                truncated = len(raw) > _MAX_CLIPBOARD_CHARS
                safe = redact_sensitive_data(raw[:_MAX_CLIPBOARD_CHARS])
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"action": "read", "text": safe, "truncated": truncated},
                )
            text = str(kwargs["text"])
            _write_clipboard_windows(text)
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": "write", "length": len(text)},
            )
        except Exception as exc:
            logger.warning("clipboard tool failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Clipboard operation failed.")
