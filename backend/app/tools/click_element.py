from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from typing import Any, Dict, Optional

from app.tools.desktop_input import _check_rate_limit
from app.tools.input_controller import get_input_backend
from app.tools.interface import ToolInterface, ToolPermission, ToolResult
from app.vision.locate import DEFAULT_MIN_CONFIDENCE, TargetLocation, locate_element_on_screen
from app.vision.processor import validate_base64_image

logger = logging.getLogger("titan.tools.click_element")


class ClickElementTool(ToolInterface):
    """Safely locate an on-screen element using screen-vision and click it in Windows."""

    @property
    def name(self) -> str:
        return "click_element"

    @property
    def description(self) -> str:
        return (
            "Visually find and click an on-screen UI element, icon, button, link, or input field. "
            "Captures the desktop screen, queries the vision provider to locate the target, "
            "validates confidence and physical coordinates (with DPI scaling awareness), "
            "and performs the requested mouse click (left, right, or double click). "
            "TITAN will NEVER guess coordinates; if confidence is low or the target is ambiguous, "
            "it does not click and returns a clarification request."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Visual target or UI element to click (e.g. 'Settings icon', 'blue submit button', 'search box')",
                },
                "button": {
                    "type": "string",
                    "enum": ["left", "right", "double"],
                    "description": "Click action to perform: 'left' (default), 'right', or 'double'",
                },
                "min_confidence": {
                    "type": "number",
                    "description": f"Minimum confidence threshold (0.0 to 1.0, default {DEFAULT_MIN_CONFIDENCE})",
                },
                "image_data": {
                    "type": "string",
                    "description": "Optional base64 encoded image to locate the element in; if omitted, captures current screen",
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
        target = args.get("target")
        if not isinstance(target, str) or not target.strip():
            return False
        button = args.get("button", "left")
        if not isinstance(button, str) or button.lower() not in ("left", "right", "double"):
            return False
        min_c = args.get("min_confidence")
        if min_c is not None:
            if not isinstance(min_c, (int, float)) or min_c < 0.0 or min_c > 1.0:
                return False
        img = args.get("image_data")
        if img is not None:
            if not isinstance(img, str) or not img.strip():
                return False
            valid, _, _ = validate_base64_image(img)
            if not valid:
                return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        target = str(kwargs.get("target", "")).strip()
        if not target:
            return ToolResult(success=False, tool=self.name, error="Target description cannot be empty.")

        button = str(kwargs.get("button", "left")).lower().strip()
        if button not in ("left", "right", "double"):
            return ToolResult(success=False, tool=self.name, error="Invalid button type. Allowed: left, right, double.")

        min_confidence = kwargs.get("min_confidence", DEFAULT_MIN_CONFIDENCE)
        try:
            min_confidence = float(min_confidence)
        except (ValueError, TypeError):
            min_confidence = DEFAULT_MIN_CONFIDENCE

        raw_img = kwargs.get("image_data")
        cleaned_b64 = None
        if raw_img:
            valid, cleaned_b64, err = validate_base64_image(raw_img)
            if not valid:
                return ToolResult(success=False, tool=self.name, error=err or "Invalid image data.")

        # 1. Locate element via screen vision
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop is not None and loop.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    loc: TargetLocation = executor.submit(
                        lambda: asyncio.run(
                            locate_element_on_screen(
                                target_description=target,
                                base64_data=cleaned_b64,
                                min_confidence=min_confidence,
                            )
                        )
                    ).result(timeout=35.0)
            else:
                loc = asyncio.run(
                    locate_element_on_screen(
                        target_description=target,
                        base64_data=cleaned_b64,
                        min_confidence=min_confidence,
                    )
                )
        except Exception as exc:
            logger.warning("Element localization failed in ClickElementTool: %s", exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Could not locate '{target}': {exc}",
            )

        # 2. Strict Safety Guards: NEVER guess coordinates
        if not loc.found or loc.x is None or loc.y is None:
            return ToolResult(
                success=False,
                tool=self.name,
                data=loc.to_dict(),
                error=loc.clarification_needed or loc.error or f"Could not find '{target}' on screen with sufficient confidence.",
            )

        backend = get_input_backend()
        screen_w, screen_h = backend.get_screen_size()

        # 3. Coordinate validation
        target_x = int(loc.x)
        target_y = int(loc.y)
        if target_x < 0 or target_y < 0 or target_x > screen_w or target_y > screen_h:
            return ToolResult(
                success=False,
                tool=self.name,
                data=loc.to_dict(),
                error=f"Identified coordinates ({target_x}, {target_y}) are outside the physical screen bounds ({screen_w}x{screen_h}).",
            )

        # 4. Perform mouse move and click
        _check_rate_limit()
        try:
            backend.mouse_move(target_x, target_y)
            if button == "double":
                click_success = backend.mouse_click(button="left", clicks=2)
            elif button == "right":
                click_success = backend.mouse_click(button="right", clicks=1)
            else:
                click_success = backend.mouse_click(button="left", clicks=1)

            if click_success:
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={
                        "target": loc.target or target,
                        "button": button,
                        "x": target_x,
                        "y": target_y,
                        "confidence": loc.confidence,
                        "element_type": loc.element_type,
                        "visible_text": loc.visible_text,
                        "clicked": True,
                    },
                )
            return ToolResult(success=False, tool=self.name, error=f"Failed to perform {button} click on '{target}'.")
        except Exception as exc:
            logger.warning("Click execution failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error=f"Could not click '{target}': {exc}")
