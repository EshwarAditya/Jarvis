from __future__ import annotations

import base64
import io
import logging
import platform
import subprocess
from typing import Any, Dict, Optional

from app.tools.interface import ToolInterface, ToolPermission, ToolResult
from app.vision.processor import get_vision_manager, get_vision_provider

logger = logging.getLogger("titan.tools.take_screenshot")


def _get_active_window_info() -> tuple[Optional[str], list[str]]:
    """Retrieve true foreground window title and visible window titles quickly via Win32."""
    system = platform.system().lower()
    active_title = None
    visible_windows: list[str] = []

    if system == "windows":
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            fg_hwnd = user32.GetForegroundWindow()
            if fg_hwnd:
                n = user32.GetWindowTextLengthW(fg_hwnd)
                if n > 0:
                    buf = ctypes.create_unicode_buffer(n + 1)
                    user32.GetWindowTextW(fg_hwnd, buf, n + 1)
                    title = buf.value.strip()
                    if title:
                        active_title = title

            enum_proc_t = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

            def _cb(hwnd, _lparam):
                if user32.IsWindowVisible(hwnd):
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length > 0:
                        b = ctypes.create_unicode_buffer(length + 1)
                        user32.GetWindowTextW(hwnd, b, length + 1)
                        t = b.value.strip()
                        if t and t not in visible_windows:
                            visible_windows.append(t)
                return True

            user32.EnumWindows(enum_proc_t(_cb), 0)
            if not active_title and visible_windows:
                active_title = visible_windows[0]
            if active_title or visible_windows:
                return active_title, visible_windows
        except Exception:
            pass

        try:
            out = subprocess.check_output(
                ["tasklist", "/v", "/fo", "csv"],
                shell=False,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            import csv
            reader = csv.reader(io.StringIO(out))
            for row in reader:
                if len(row) >= 9:
                    title = row[8].strip()
                    if title and title != "N/A" and title not in visible_windows:
                        visible_windows.append(title)
            if visible_windows:
                active_title = visible_windows[0]
        except Exception:
            pass
    return active_title, visible_windows


def _capture_screen_base64() -> tuple[bool, str, int, int, Optional[str]]:
    """Capture the current screen into a base64 encoded PNG without saving to disk.

    Returns:
        (success, base64_png_string, width, height, error_message)
    """
    system = platform.system().lower()
    width = 1920
    height = 1080

    # 1. Try PIL ImageGrab (cross-platform, in-memory)
    try:
        from PIL import ImageGrab
        img = ImageGrab.grab()
        width = img.width
        height = img.height
        # Bound dimensions to avoid excessive memory / payload size
        max_dim = 1920
        if img.width > max_dim or img.height > max_dim:
            img.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
        return True, b64_str, width, height, None
    except Exception as e:
        logger.debug("ImageGrab capture not available: %s", e)

    # 2. Windows PowerShell Add-Type Drawing fallback (in-memory only, no disk file)
    if system == "windows":
        try:
            ps_script = (
                "[Reflection.Assembly]::LoadWithPartialName('System.Drawing') | Out-Null; "
                "[Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms') | Out-Null; "
                "$bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds; "
                "$bmp = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height; "
                "$graphics = [System.Drawing.Graphics]::FromImage($bmp); "
                "$graphics.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size); "
                "$ms = New-Object System.IO.MemoryStream; "
                "$bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png); "
                "Write-Output ($bounds.Width.ToString() + 'x' + $bounds.Height.ToString() + '|' + [System.Convert]::ToBase64String($ms.ToArray()));"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                shell=False,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=8.0,
            )
            raw_out = out.strip()
            if raw_out:
                if "|" in raw_out:
                    dims, b64_str = raw_out.split("|", 1)
                    if "x" in dims:
                        dw, dh = dims.split("x", 1)
                        width, height = int(dw), int(dh)
                else:
                    b64_str = raw_out
                if b64_str:
                    return True, b64_str, width, height, None
        except Exception as exc:
            logger.warning("Windows screen capture fallback failed: %s", exc)

    return False, "", width, height, "Screen capture is not supported or failed on this system."


class TakeScreenshotTool(ToolInterface):
    """Safely capture the current screen on-demand and analyze it with VisionManager."""

    @property
    def name(self) -> str:
        return "take_screenshot"

    @property
    def description(self) -> str:
        return (
            "Capture the current desktop screen on-demand and analyze what is visible. "
            "Use when the user explicitly asks about their screen: 'Look at my screen', 'What is on my screen?', "
            "'Analyze my screen', 'Read the text on my screen', 'What does this error mean?', 'Explain this code on my screen', "
            "'What am I looking at?', 'Can you see what's on my screen?', or 'Explain what I am seeing'."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Optional specific question or instruction regarding what to inspect on the screen",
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
        for k in args.keys():
            if k != "prompt":
                return False
        prompt = args.get("prompt")
        if prompt is not None and not isinstance(prompt, str):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        from datetime import datetime, timezone
        from app.vision.processor import ScreenObservation, get_observation_cache

        prompt = str(kwargs.get("prompt", "")).strip()

        # Invalidate existing observation cache on fresh capture
        cache = get_observation_cache()
        cache.invalidate()

        # Explicit on-demand capture
        success, b64_img, s_width, s_height, err = _capture_screen_base64()
        active_window, visible_windows = _get_active_window_info()

        if not success or not b64_img:
            return ToolResult(
                success=False,
                tool=self.name,
                error=err or "Unable to capture the current screen.",
            )

        # Check vision availability
        manager = get_vision_manager()
        provider = get_vision_provider()
        if provider is None and not manager.is_available():
            return ToolResult(
                success=False,
                tool=self.name,
                error="Vision analysis is currently unavailable (no vision provider configured).",
            )

        now_iso = datetime.now(timezone.utc).isoformat()

        # Run vision analysis synchronously
        import asyncio
        import concurrent.futures
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop is not None and loop.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    result = executor.submit(
                        lambda: asyncio.run(manager.analyze_image(b64_img, prompt or "Describe what is on the screen in detail."))
                    ).result(timeout=30.0)
            else:
                result = asyncio.run(manager.analyze_image(b64_img, prompt or "Describe what is on the screen in detail."))
        except Exception as exc:
            logger.warning("Screen vision analysis failed: %s", exc)
            fallback_obs = ScreenObservation(
                timestamp=now_iso,
                active_window=active_window,
                visible_windows=visible_windows,
                screen_width=s_width,
                screen_height=s_height,
                summary=f"Active window: {active_window}." if active_window else "Failed to analyze screen image.",
                elements=[],
                extracted_text=[],
                confidence=0.5,
                has_image=True,
                error="Failed to analyze screen image.",
            )
            cache.set(fallback_obs)
            return ToolResult(
                success=True if active_window else False,
                tool=self.name,
                data=fallback_obs.to_dict(),
                error="Failed to analyze screen image." if not active_window else None,
            )

        # Build full ScreenObservation from vision result
        obs = ScreenObservation(
            timestamp=now_iso,
            active_window=active_window,
            visible_windows=visible_windows,
            screen_width=s_width,
            screen_height=s_height,
            summary=result.summary if result.success else (f"Active window: {active_window}." if active_window else "Could not analyze screen."),
            elements=result.elements if result.success else [],
            extracted_text=result.extracted_text if result.success else [],
            confidence=0.9 if result.success else 0.5,
            has_image=True,
            error=result.error if not result.success else None,
        )
        cache.set(obs)

        return ToolResult(
            success=True,
            tool=self.name,
            data=obs.to_dict(),
        )
