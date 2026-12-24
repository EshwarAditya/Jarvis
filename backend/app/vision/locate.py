from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.vision.processor import (
    BoundingBox,
    ScreenObservation,
    UIElement,
    VisionProvider,
    get_observation_cache,
    get_vision_manager,
    get_vision_provider,
)
from app.tools.take_screenshot import _capture_screen_base64

logger = logging.getLogger("titan.vision.locate")

DEFAULT_MIN_CONFIDENCE = 0.60

ELEMENT_LOCATE_SYSTEM_PROMPT = (
    "You are a precise UI element localization assistant for TITAN desktop automation.\n"
    "Given a screenshot of the user\'s desktop and a target UI element description, "
    "locate the requested target precisely on the screen.\n"
    "Respond ONLY with valid JSON matching this schema:\n"
    "{\n"
    '  "found": true,\n'
    '  "target": "description of the target requested",\n'
    '  "visible_text": "exact visible text if any, or empty string",\n'
    '  "element_type": "button|icon|input_field|text|tab|menu_item|checkbox|window|element",\n'
    '  "box": {"x": 100, "y": 200, "width": 80, "height": 30},\n'
    '  "confidence": 0.95,\n'
    '  "ambiguous_candidates": 1,\n'
    '  "clarification_needed": null\n'
    "}\n"
    "RULES:\n"
    "1. 'box' coordinates x and y must be pixel coordinates from the top-left (0,0) of the image.\n"
    "2. If the element is not found on screen, set found: false, box: null, confidence: 0.0.\n"
    "3. If there are multiple matching elements that are ambiguous (e.g. user said 'the button' but there are 3 different buttons), "
    "set 'ambiguous_candidates' to the count and 'clarification_needed' to a brief question asking which one to interact with.\n"
    "4. 'confidence' must be a float between 0.0 and 1.0 reflecting how sure you are that this is the exact intended target.\n"
    "5. Return ONLY the raw JSON object, without markdown formatting or code blocks."
)


class TargetLocation(BaseModel):
    """Structured location result for a requested UI element on screen."""
    found: bool = Field(description="Whether the target element was detected")
    target: str = Field(default="", description="Description of the target requested")
    visible_text: str = Field(default="", description="Visible text label on the element")
    element_type: str = Field(default="element", description="Type of element (button, icon, input_field, etc.)")
    box: Optional[BoundingBox] = Field(default=None, description="Bounding box in pixels")
    x: Optional[int] = Field(default=None, description="Center X coordinate in pixels")
    y: Optional[int] = Field(default=None, description="Center Y coordinate in pixels")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Detection confidence score")
    ambiguous_candidates: int = Field(default=1, description="Number of possible matching candidates found")
    clarification_needed: Optional[str] = Field(default=None, description="Clarification request if ambiguous or confidence too low")
    error: Optional[str] = Field(default=None, description="Error explanation if localization failed")

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def parse_locate_response(
    raw_content: str,
    target_query: str,
    screen_width: int = 1920,
    screen_height: int = 1080,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> TargetLocation:
    """Parse and validate vision model output into a validated TargetLocation."""
    if not isinstance(raw_content, str) or not raw_content.strip():
        return TargetLocation(
            found=False,
            target=target_query,
            error="Vision model returned empty response.",
        )

    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        data = json.loads(cleaned)
    except Exception as exc:
        logger.warning("Failed to parse JSON from vision model: %s", exc)
        return TargetLocation(
            found=False,
            target=target_query,
            error="Malformed vision model output. Could not parse structured JSON.",
        )

    if not isinstance(data, dict):
        return TargetLocation(
            found=False,
            target=target_query,
            error="Malformed vision output: expected JSON object.",
        )

    found = bool(data.get("found", False))
    target = str(data.get("target") or target_query).strip()
    visible_text = str(data.get("visible_text") or "").strip()
    element_type = str(data.get("element_type") or "element").strip().lower()
    ambiguous_candidates = int(data.get("ambiguous_candidates", 1) or 1)
    clarification_needed = data.get("clarification_needed")
    if clarification_needed:
        clarification_needed = str(clarification_needed).strip()

    try:
        confidence = float(data.get("confidence", 0.0))
    except (ValueError, TypeError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    if not found:
        return TargetLocation(
            found=False,
            target=target,
            visible_text=visible_text,
            element_type=element_type,
            confidence=confidence,
            ambiguous_candidates=ambiguous_candidates,
            clarification_needed=clarification_needed or f"I couldn't locate '{target}' on your screen.",
            error="Target not found on screen.",
        )

    # Validate multiple candidates / ambiguity
    if ambiguous_candidates > 1:
        clarification = clarification_needed or f"I found {ambiguous_candidates} possible matches for '{target}'. Which one would you like me to use?"
        return TargetLocation(
            found=False,
            target=target,
            visible_text=visible_text,
            element_type=element_type,
            confidence=confidence,
            ambiguous_candidates=ambiguous_candidates,
            clarification_needed=clarification,
            error="Multiple possible targets detected.",
        )

    # Validate bounding box and coordinates
    box_dict = data.get("box")
    if not isinstance(box_dict, dict):
        # Check if direct x, y were provided
        raw_x = data.get("x")
        raw_y = data.get("y")
        if isinstance(raw_x, (int, float)) and isinstance(raw_y, (int, float)):
            center_x = int(raw_x)
            center_y = int(raw_y)
            box = BoundingBox(x=max(0, center_x - 10), y=max(0, center_y - 10), width=20, height=20)
        else:
            return TargetLocation(
                found=False,
                target=target,
                error="Malformed vision output: missing valid bounding box or coordinates.",
            )
    else:
        try:
            bx = int(box_dict.get("x", 0))
            by = int(box_dict.get("y", 0))
            bw = int(box_dict.get("width", 0))
            bh = int(box_dict.get("height", 0))
            box = BoundingBox(x=bx, y=by, width=bw, height=bh)
            center_x = bx + (bw // 2)
            center_y = by + (bh // 2)
        except Exception:
            return TargetLocation(
                found=False,
                target=target,
                error="Malformed bounding box coordinates.",
            )

    # Validate coordinates inside screen bounds
    if (
        center_x < 0
        or center_y < 0
        or center_x > screen_width
        or center_y > screen_height
    ):
        return TargetLocation(
            found=False,
            target=target,
            box=box,
            x=center_x,
            y=center_y,
            confidence=confidence,
            error=f"Calculated coordinates ({center_x}, {center_y}) are outside screen bounds (0..{screen_width}, 0..{screen_height}).",
        )

    # Validate confidence threshold
    if confidence < min_confidence:
        clarification = (
            clarification_needed
            or f"I think I see '{target}', but my confidence is low ({confidence:.0%}). Could you clarify where it is located?"
        )
        return TargetLocation(
            found=False,
            target=target,
            visible_text=visible_text,
            element_type=element_type,
            box=box,
            x=center_x,
            y=center_y,
            confidence=confidence,
            clarification_needed=clarification,
            error=f"Confidence {confidence:.2f} is below required threshold {min_confidence:.2f}.",
        )

    return TargetLocation(
        found=True,
        target=target,
        visible_text=visible_text,
        element_type=element_type,
        box=box,
        x=center_x,
        y=center_y,
        confidence=confidence,
        ambiguous_candidates=1,
        clarification_needed=None,
    )


async def locate_element_on_screen(
    target_description: str,
    base64_data: Optional[str] = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> TargetLocation:
    """Capture screen (if not supplied) and locate a UI element using OpenRouterVisionProvider."""
    target_clean = target_description.strip()
    if not target_clean:
        return TargetLocation(
            found=False,
            target="",
            error="Target description cannot be empty.",
        )

    # 1. Capture screen if not provided
    if base64_data is None:
        success, b64_img, s_width, s_height, err = _capture_screen_base64()
        if not success or not b64_img:
            return TargetLocation(
                found=False,
                target=target_clean,
                error=err or "Unable to capture the current screen.",
            )
    else:
        b64_img = base64_data
        s_width, s_height = 1920, 1080

    # 2. Get configured vision provider
    provider = get_vision_provider()
    if provider is None:
        manager = get_vision_manager()
        if not manager.is_available():
            return TargetLocation(
                found=False,
                target=target_clean,
                error="Vision analysis is currently unavailable (no vision provider configured).",
            )
        provider = manager.provider

    # 3. Query vision provider with localization prompt
    loc_prompt = (
        f"{ELEMENT_LOCATE_SYSTEM_PROMPT}\n\n"
        f"TARGET TO LOCATE: \"{target_clean}\"\n"
        "Screen Resolution: 1920x1080."
    )

    try:
        result = await provider.analyze_image(b64_img, prompt=loc_prompt)
        # Parse result: provider might return raw JSON in summary or pre-structured
        raw_text = result.summary
        parsed = parse_locate_response(
            raw_text,
            target_query=target_clean,
            screen_width=s_width,
            screen_height=s_height,
            min_confidence=min_confidence,
        )

        # Fallback: check if provider populated elements list in VisionResult directly
        if not parsed.found and result.elements and not parsed.error == "Multiple possible targets detected.":
            for el in result.elements:
                if el.box and (target_clean.lower() in el.label.lower() or target_clean.lower() in el.type.lower()):
                    cx = el.box.x + (el.box.width // 2)
                    cy = el.box.y + (el.box.height // 2)
                    if 0 <= cx <= s_width and 0 <= cy <= s_height and el.confidence >= min_confidence:
                        return TargetLocation(
                            found=True,
                            target=target_clean,
                            visible_text=el.label,
                            element_type=el.type,
                            box=el.box,
                            x=cx,
                            y=cy,
                            confidence=el.confidence,
                        )

        return parsed
    except Exception as exc:
        logger.warning("Element localization failed: %s", exc)
        return TargetLocation(
            found=False,
            target=target_clean,
            error=f"Localization failed: {exc}",
        )
