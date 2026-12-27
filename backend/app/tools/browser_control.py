from __future__ import annotations

import json
import logging
import platform
import time
import urllib.request
import webbrowser
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.browser_control")

_BROWSER_KEYWORDS = ("chrome", "edge", "microsoft edge", "brave", "firefox", "opera", "vivaldi")
_VALID_ACTIONS = (
    "new_tab",
    "open_url",
    "close_tab",
    "reopen_tab",
    "next_tab",
    "prev_tab",
    "switch_tab",
    "list_tabs",
    "focus_browser",
)
_CDP_URL = "http://127.0.0.1:9222/json/list"
_KEYEVENTF_KEYUP = 0x0002
_SW_RESTORE = 9


def _is_safe_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _send_hotkey(vks: List[int]) -> None:
    import ctypes
    user32 = ctypes.windll.user32
    for vk in vks:
        user32.keybd_event(vk, 0, 0, 0)
        time.sleep(0.01)
    time.sleep(0.03)
    for vk in reversed(vks):
        user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)
        time.sleep(0.01)


def _list_browser_windows_win32() -> List[Dict[str, Any]]:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    windows: List[Dict[str, Any]] = []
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
        if title and any(k in title.lower() for k in _BROWSER_KEYWORDS):
            windows.append({"hwnd": int(hwnd), "title": title})
        return True

    user32.EnumWindows(enum_proc_t(_cb), 0)
    return windows


def _focus_browser_win32(preferred: Optional[str] = None) -> Optional[Dict[str, Any]]:
    windows = _list_browser_windows_win32()
    if not windows:
        return None
    target = windows[0]
    if preferred:
        needle = preferred.strip().lower()
        for w in windows:
            if needle in w["title"].lower():
                target = w
                break
    import ctypes
    user32 = ctypes.windll.user32
    user32.ShowWindow(target["hwnd"], _SW_RESTORE)
    user32.SetForegroundWindow(target["hwnd"])
    time.sleep(0.1)
    return target


def _list_cdp_tabs(timeout: float = 0.6) -> List[Dict[str, str]]:
    """Query local Chrome/Edge CDP debug endpoint if running (never fails hard)."""
    try:
        req = urllib.request.Request(_CDP_URL, headers={"User-Agent": "TITAN/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8", errors="replace"))
        tabs: List[Dict[str, str]] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("type") == "page":
                    tabs.append({
                        "title": str(item.get("title", "")).strip(),
                        "url": str(item.get("url", "")).strip(),
                        "id": str(item.get("id", "")).strip(),
                        "source": "cdp",
                    })
        return tabs
    except Exception:
        return []


class BrowserControlTool(ToolInterface):
    """Antigravity-style browser tab & window manager (CDP-aware with Win32 fallback)."""

    @property
    def name(self) -> str:
        return "browser_control"

    @property
    def description(self) -> str:
        return (
            "Manage browser tabs and windows like an agent: open a new tab or URL, "
            "switch tabs (next, previous, or index 1-9), close/reopen tabs, focus browser, "
            "or list open browser tabs/windows."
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
                    "description": "Browser tab action to perform.",
                },
                "url": {
                    "type": "string",
                    "description": "URL to open for 'open_url' or optional URL for 'new_tab'.",
                },
                "index": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 9,
                    "description": "Tab number (1-9) when action is 'switch_tab'.",
                },
                "browser": {
                    "type": "string",
                    "description": "Optional browser name hint (e.g. 'chrome', 'edge', 'brave').",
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
        url = args.get("url")
        if action == "open_url":
            if not isinstance(url, str) or not _is_safe_url(url):
                return False
        elif url is not None and (not isinstance(url, str) or (url.strip() and not _is_safe_url(url))):
            return False
        idx = args.get("index")
        if action == "switch_tab":
            if isinstance(idx, bool) or not isinstance(idx, int) or not (1 <= idx <= 9):
                return False
        elif idx is not None and (isinstance(idx, bool) or not isinstance(idx, int) or not (1 <= idx <= 9)):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid browser_control arguments.")

        action = str(kwargs["action"]).strip().lower()
        url = str(kwargs.get("url") or "").strip()
        index = kwargs.get("index")
        browser_hint = kwargs.get("browser")

        if action == "list_tabs":
            cdp_tabs = _list_cdp_tabs()
            if cdp_tabs:
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"action": "list_tabs", "source": "cdp", "tabs": cdp_tabs, "count": len(cdp_tabs)},
                )
            if platform.system().lower() == "windows":
                wins = _list_browser_windows_win32()
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"action": "list_tabs", "source": "win32_windows", "tabs": wins, "count": len(wins)},
                )
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": "list_tabs", "source": "none", "tabs": [], "count": 0},
            )

        if action == "open_url" or (action == "new_tab" and url):
            try:
                webbrowser.open_new_tab(url)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"action": action, "url": url, "opened": True},
                )
            except Exception as exc:
                logger.warning("browser_control open_new_tab failed: %s", exc)
                return ToolResult(success=False, tool=self.name, error="Failed to open URL in browser tab.")

        if platform.system().lower() != "windows":
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": action, "simulated": True},
            )

        try:
            focused = _focus_browser_win32(str(browser_hint) if browser_hint else None)
            if focused is None and action != "focus_browser":
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error="No open browser window (Chrome/Edge/Brave/Firefox) was found.",
                )
            if action == "focus_browser":
                if focused is None:
                    return ToolResult(success=False, tool=self.name, error="No open browser window found.")
                return ToolResult(success=True, tool=self.name, data={"action": action, "window": focused["title"]})

            vk_ctrl, vk_shift, vk_tab = 0x11, 0x10, 0x09
            if action == "new_tab":
                _send_hotkey([vk_ctrl, ord("T")])
            elif action == "close_tab":
                _send_hotkey([vk_ctrl, ord("W")])
            elif action == "reopen_tab":
                _send_hotkey([vk_ctrl, vk_shift, ord("T")])
            elif action == "next_tab":
                _send_hotkey([vk_ctrl, vk_tab])
            elif action == "prev_tab":
                _send_hotkey([vk_ctrl, vk_shift, vk_tab])
            elif action == "switch_tab":
                _send_hotkey([vk_ctrl, ord(str(int(index)))])

            return ToolResult(
                success=True,
                tool=self.name,
                data={
                    "action": action,
                    "window": focused["title"] if focused else None,
                    "index": index if action == "switch_tab" else None,
                },
            )
        except Exception as exc:
            logger.warning("browser_control failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Browser control action failed.")
