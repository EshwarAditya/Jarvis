from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from typing import Any, Dict, Optional

from app.tools.interface import ToolInterface, ToolPermission, ToolResult
from app.vision.locate import DEFAULT_MIN_CONFIDENCE, TargetLocation, locate_element_on_screen
from app.vision.processor import validate_base64_image

logger = logging.getLogger("titan.tools.locate_element")


class LocateElementTool(ToolInterface):
    """Safely locate a target UI element on screen using screen capture and OpenRouterVisionProvider."""

    @property
    def name(self) -> str:
        return "locate_element"

    @property
    def description(self) -> str:
        return (
            "Locate a specific visual UI element, icon, button, input field, or link on the computer screen. "
            "Captures the desktop screen, queries the vision provider, and returns validated structured coordinates (x, y), "
            "bounding box, element type, visible text, and confidence. "
            "Use before interacting with an on-screen element (e.g., 'click the Settings icon', 'find the blue submit button')."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Description of the UI element to find (e.g. 'Settings icon', 'Submit button', 'Search bar')",
                },
                "image_data": {
                    "type": "string",
                    "description": "Optional base64 encoded image to locate the element in; if omitted, captures current screen",
                },
                "min_confidence": {
                    "type": "number",
                    "description": f"Minimum confidence threshold (0.0 to 1.0, default {DEFAULT_MIN_CONFIDENCE})",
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

        # Run async localization synchronously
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
            logger.warning("LocateElementTool failed: %s", exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Could not locate '{target}': {exc}",
            )

        if not loc.found:
            return ToolResult(
                success=False,
                tool=self.name,
                data=loc.to_dict(),
                error=loc.clarification_needed or loc.error or f"Target '{target}' could not be located.",
            )

        return ToolResult(
            success=True,
            tool=self.name,
            data=loc.to_dict(),
        )
