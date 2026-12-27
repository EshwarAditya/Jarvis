from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import logging
import platform
from typing import Any, Dict, List, Optional, Tuple

from .browser_control import _list_browser_windows_win32, _list_cdp_tabs
from .interface import ToolInterface, ToolPermission, ToolResult
from .safety import is_sensitive_vision_query, redact_sensitive_data
from .take_screenshot import _capture_screen_base64

logger = logging.getLogger("titan.tools.read_browser_screen")


def _capture_browser_window_base64(browser_hint: Optional[str] = None) -> Tuple[bool, str, Optional[str], Tuple[int, int], Optional[str]]:
    """Capture the active/matching browser window region in-memory, falling back to full screen."""
    if platform.system().lower() == "windows":
        try:
            import ctypes
            from ctypes import wintypes
            from PIL import ImageGrab

            wins = _list_browser_windows_win32()
            target = None
            if wins:
                if browser_hint:
                    needle = browser_hint.strip().lower()
                    target = next((w for w in wins if needle in w["title"].lower()), wins[0])
                else:
                    target = wins[0]

            if target is not None:
                rect = wintypes.RECT()
                if ctypes.windll.user32.GetWindowRect(target["hwnd"], ctypes.byref(rect)):
                    left, top, right, bottom = int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)
                    if right - left > 100 and bottom - top > 100:
                        img = ImageGrab.grab(bbox=(left, top, right, bottom))
                        w, h = img.width, img.height
                        if w > 1920 or h > 1920:
                            img.thumbnail((1920, 1920))
                        buf = io.BytesIO()
                        img.save(buf, format="PNG")
                        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                        return True, b64, target["title"], (w, h), None
        except Exception as exc:
            logger.debug("Browser bbox capture fallback to full screen: %s", exc)

    ok, b64, sw, sh, err = _capture_screen_base64()
    return ok, b64, None, (sw, sh), err


class ReadBrowserScreenTool(ToolInterface):
    """Gemini-style Chrome/browser screen reader that answers questions and suggests next actions."""

    @property
    def name(self) -> str:
        return "read_browser_screen"

    @property
    def description(self) -> str:
        return (
            "Read what is currently displayed in Chrome/Edge/Brave/Firefox, answer the user's question "
            "about the page, and give concise actionable suggestions for what to do next."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "What you want to know or ask about the current browser page.",
                },
                "browser": {
                    "type": "string",
                    "description": "Optional browser name hint (e.g. 'chrome', 'edge').",
                },
                "include_suggestions": {
                    "type": "boolean",
                    "description": "Include 2-3 actionable next-step suggestions (default true).",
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
        for k in ("question", "browser"):
            v = args.get(k)
            if v is not None and not isinstance(v, str):
                return False
        inc = args.get("include_suggestions")
        if inc is not None and not isinstance(inc, bool):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid read_browser_screen arguments.")

        question = str(kwargs.get("question") or "").strip()
        browser_hint = str(kwargs.get("browser") or "").strip() or None
        include_suggestions = bool(kwargs.get("include_suggestions", True))

        if question and is_sensitive_vision_query(question):
            return ToolResult(
                success=False,
                tool=self.name,
                error="For your privacy, I won't read passwords, card numbers, or secret tokens from the browser.",
            )

        cdp_tabs = _list_cdp_tabs()
        active_tab_url = cdp_tabs[0]["url"] if cdp_tabs else None
        active_tab_title = cdp_tabs[0]["title"] if cdp_tabs else None

        ok, b64_img, win_title, (sw, sh), err = _capture_browser_window_base64(browser_hint)
        if not ok or not b64_img:
            return ToolResult(
                success=False,
                tool=self.name,
                error=err or "Could not capture the browser screen.",
            )

        from app.vision.processor import get_vision_manager, get_vision_provider

        manager = get_vision_manager()
        provider = get_vision_provider()
        if provider is None and not manager.is_available():
            return ToolResult(
                success=False,
                tool=self.name,
                error="Vision analysis is currently unavailable (no vision provider configured).",
            )

        prompt_parts: List[str] = [
            "You are reading the user's web browser screen (Gemini-style page assistant)."
        ]
        if win_title:
            prompt_parts.append(f"Window title: {redact_sensitive_data(win_title)}")
        if active_tab_url:
            prompt_parts.append(f"Page URL: {active_tab_url}")
        if question:
            prompt_parts.append(f"User question: {redact_sensitive_data(question)}")
        else:
            prompt_parts.append("Summarize what is currently on this browser page.")
        if include_suggestions:
            prompt_parts.append(
                "In your summary, clearly answer the question AND include 2 to 3 brief, practical suggestions for what the user can do next on this page."
            )
        vision_prompt = "\n".join(prompt_parts)

        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None and loop.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    result = pool.submit(
                        lambda: asyncio.run(manager.analyze_image(b64_img, vision_prompt))
                    ).result(timeout=30.0)
            else:
                result = asyncio.run(manager.analyze_image(b64_img, vision_prompt))
        except Exception as exc:
            logger.warning("read_browser_screen vision error: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Failed to analyze browser screen.")

        if not result.success:
            return ToolResult(
                success=False,
                tool=self.name,
                error=result.error or "Could not analyze browser screen.",
            )

        return ToolResult(
            success=True,
            tool=self.name,
            data={
                "window_title": win_title or active_tab_title,
                "url": active_tab_url,
                "capture_size": {"width": sw, "height": sh},
                "summary": redact_sensitive_data(result.summary),
                "extracted_text": [redact_sensitive_data(t) for t in result.extracted_text],
                "elements_count": len(result.elements),
            },
        )
