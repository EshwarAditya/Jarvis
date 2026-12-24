from __future__ import annotations

import logging
from typing import Any, Dict

from app.tools.interface import ToolInterface, ToolPermission, ToolResult
from app.vision.processor import get_vision_provider, validate_base64_image

logger = logging.getLogger("titan.tools.analyze_screen")


class AnalyzeScreenTool(ToolInterface):
    """Safely analyze a screenshot/image and return structured visual information."""

    @property
    def name(self) -> str:
        return "analyze_screen"

    @property
    def description(self) -> str:
        return (
            "Analyze a screenshot or image provided in base64 format. "
            "Returns structured visual data: visible UI elements, buttons, fields, approximate locations, and OCR text."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["image_data"],
            "properties": {
                "image_data": {
                    "type": "string",
                    "description": "Base64-encoded image data or data URI",
                },
                "prompt": {
                    "type": "string",
                    "description": "Optional specific focus or question about the image",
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
        img = args.get("image_data")
        if not isinstance(img, str) or not img.strip():
            return False
        is_valid, _, _ = validate_base64_image(img)
        return is_valid

    def execute(self, **kwargs) -> ToolResult:
        img_raw = kwargs.get("image_data", "")
        is_valid, cleaned_data, err = validate_base64_image(img_raw)
        if not is_valid:
            return ToolResult(
                success=False,
                tool=self.name,
                error=err or "Invalid image data provided.",
            )

        provider = get_vision_provider()
        if provider is None:
            return ToolResult(
                success=False,
                tool=self.name,
                error="Vision analysis is currently unavailable (no vision provider configured).",
            )

        prompt = str(kwargs.get("prompt", "")).strip()

        # Run async vision analyzer synchronously within tool execute
        import asyncio
        import concurrent.futures
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop is not None and loop.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    result = executor.submit(lambda: asyncio.run(provider.analyze_image(cleaned_data, prompt))).result(timeout=30.0)
            else:
                result = asyncio.run(provider.analyze_image(cleaned_data, prompt))
        except Exception as exc:
            logger.warning("Vision tool execution failed: %s", exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error="Failed to process image.",
            )

        from datetime import datetime, timezone
        from app.vision.processor import ScreenObservation, get_observation_cache

        now_iso = datetime.now(timezone.utc).isoformat()
        obs = ScreenObservation(
            timestamp=now_iso,
            active_window=None,
            visible_windows=[],
            screen_width=1920,
            screen_height=1080,
            summary=result.summary,
            elements=result.elements,
            extracted_text=result.extracted_text,
            confidence=0.9 if result.success else 0.5,
            has_image=True,
            error=result.error if not result.success else None,
        )
        get_observation_cache().set(obs)

        return ToolResult(
            success=True,
            tool=self.name,
            data=obs.to_dict(),
        )
