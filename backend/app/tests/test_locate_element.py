"""Focused tests for UI element localization, structured parsing, coordinate validation,
and confidence validation.
"""

import json
import pytest
from unittest.mock import AsyncMock, patch

from app.vision.locate import (
    DEFAULT_MIN_CONFIDENCE,
    TargetLocation,
    locate_element_on_screen,
    parse_locate_response,
)
from app.tools.locate_element import LocateElementTool
from app.vision.processor import (
    BoundingBox,
    MockVisionProvider,
    UIElement,
    VisionResult,
    set_vision_provider,
)


@pytest.fixture(autouse=True)
def clean_vision_provider():
    yield
    set_vision_provider(None)


# ==============================================================================
# 1. Structured Target Parsing Tests
# ==============================================================================

class TestStructuredTargetParsing:
    def test_parse_valid_json_response(self):
        valid_json = json.dumps({
            "found": True,
            "target": "Settings icon",
            "visible_text": "Settings",
            "element_type": "icon",
            "box": {"x": 800, "y": 400, "width": 100, "height": 40},
            "confidence": 0.94,
            "ambiguous_candidates": 1,
        })
        res = parse_locate_response(valid_json, target_query="Settings icon")
        assert res.found is True
        assert res.target == "Settings icon"
        assert res.visible_text == "Settings"
        assert res.element_type == "icon"
        assert res.box == BoundingBox(x=800, y=400, width=100, height=40)
        assert res.x == 850
        assert res.y == 420
        assert res.confidence == 0.94
        assert res.clarification_needed is None

    def test_parse_markdown_fenced_json(self):
        fenced_json = """```json
{
  "found": true,
  "target": "Blue Submit Button",
  "visible_text": "Submit",
  "element_type": "button",
  "box": {"x": 300, "y": 600, "width": 120, "height": 50},
  "confidence": 0.88,
  "ambiguous_candidates": 1
}
```"""
        res = parse_locate_response(fenced_json, target_query="Blue Submit Button")
        assert res.found is True
        assert res.target == "Blue Submit Button"
        assert res.x == 360
        assert res.y == 625
        assert res.confidence == 0.88

    def test_parse_malformed_json(self):
        malformed = "{found: true, target: invalid json without quotes"
        res = parse_locate_response(malformed, target_query="Settings")
        assert res.found is False
        assert "Malformed vision model output" in res.error

    def test_parse_empty_content(self):
        res = parse_locate_response("", target_query="Search bar")
        assert res.found is False
        assert "empty response" in res.error


# ==============================================================================
# 2. Target Not Found & Ambiguity Handling
# ==============================================================================

class TestTargetNotFoundAndAmbiguity:
    def test_target_not_found(self):
        not_found_json = json.dumps({
            "found": False,
            "target": "Spotify icon",
            "confidence": 0.0,
            "clarification_needed": "I couldn't locate Spotify on your screen.",
        })
        res = parse_locate_response(not_found_json, target_query="Spotify icon")
        assert res.found is False
        assert res.target == "Spotify icon"
        assert "Target not found" in res.error
        assert "couldn't locate Spotify" in res.clarification_needed

    def test_multiple_ambiguous_targets(self):
        ambiguous_json = json.dumps({
            "found": True,
            "target": "the blue button",
            "box": {"x": 200, "y": 200, "width": 50, "height": 30},
            "confidence": 0.90,
            "ambiguous_candidates": 3,
            "clarification_needed": "I see 3 blue buttons: 'Save', 'Submit', and 'Next'. Which one do you mean?",
        })
        res = parse_locate_response(ambiguous_json, target_query="the blue button")
        # Must NOT be marked found for automated clicking if ambiguous!
        assert res.found is False
        assert res.ambiguous_candidates == 3
        assert "Multiple possible targets" in res.error
        assert "Which one do you mean?" in res.clarification_needed


# ==============================================================================
# 3. Coordinate Validation
# ==============================================================================

class TestCoordinateValidation:
    def test_coordinates_within_screen_bounds(self):
        valid_json = json.dumps({
            "found": True,
            "target": "Save",
            "box": {"x": 100, "y": 100, "width": 50, "height": 20},
            "confidence": 0.95,
        })
        res = parse_locate_response(valid_json, target_query="Save", screen_width=1920, screen_height=1080)
        assert res.found is True
        assert res.x == 125
        assert res.y == 110

    def test_coordinates_outside_screen_bounds_rejected(self):
        out_of_bounds_json = json.dumps({
            "found": True,
            "target": "Offscreen menu",
            "box": {"x": 2500, "y": 1200, "width": 50, "height": 20},
            "confidence": 0.95,
        })
        res = parse_locate_response(out_of_bounds_json, target_query="Offscreen menu", screen_width=1920, screen_height=1080)
        assert res.found is False
        assert "outside screen bounds" in res.error

    def test_negative_coordinates_rejected(self):
        neg_json = json.dumps({
            "found": True,
            "target": "Negative element",
            "box": {"x": -200, "y": -100, "width": 50, "height": 20},
            "confidence": 0.95,
        })
        res = parse_locate_response(neg_json, target_query="Negative element", screen_width=1920, screen_height=1080)
        assert res.found is False
        assert "outside screen bounds" in res.error


# ==============================================================================
# 4. Confidence Validation Thresholds
# ==============================================================================

class TestConfidenceValidation:
    def test_low_confidence_rejected_with_clarification(self):
        low_conf_json = json.dumps({
            "found": True,
            "target": "Settings icon",
            "box": {"x": 500, "y": 300, "width": 40, "height": 40},
            "confidence": 0.42,
        })
        res = parse_locate_response(
            low_conf_json,
            target_query="Settings icon",
            min_confidence=0.60,
        )
        assert res.found is False
        assert "below required threshold" in res.error
        assert "Could you clarify" in res.clarification_needed

    def test_sufficient_confidence_accepted(self):
        high_conf_json = json.dumps({
            "found": True,
            "target": "Settings icon",
            "box": {"x": 500, "y": 300, "width": 40, "height": 40},
            "confidence": 0.75,
        })
        res = parse_locate_response(
            high_conf_json,
            target_query="Settings icon",
            min_confidence=0.60,
        )
        assert res.found is True
        assert res.confidence == 0.75


# ==============================================================================
# 5. LocateElementTool Unit & Integration Execution Tests
# ==============================================================================

class TestLocateElementTool:
    def test_tool_schema_and_validation(self):
        tool = LocateElementTool()
        assert tool.name == "locate_element"
        assert tool.validate_args({"target": "Settings icon"}) is True
        assert tool.validate_args({"target": ""}) is False
        assert tool.validate_args({}) is False
        assert tool.validate_args({"target": "Button", "min_confidence": 0.8}) is True
        assert tool.validate_args({"target": "Button", "min_confidence": 1.5}) is False

    def test_tool_successful_localization(self):
        mock_output = json.dumps({
            "found": True,
            "target": "Settings icon",
            "visible_text": "Settings",
            "element_type": "icon",
            "box": {"x": 850, "y": 420, "width": 30, "height": 30},
            "confidence": 0.94,
        })
        mock_provider = MockVisionProvider(VisionResult(success=True, summary=mock_output))
        set_vision_provider(mock_provider)

        tool = LocateElementTool()
        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            res = tool.execute(target="Settings icon")
            assert res.success is True
            assert res.data["found"] is True
            assert res.data["x"] == 865
            assert res.data["y"] == 435
            assert res.data["confidence"] == 0.94

    def test_tool_low_confidence_blocks_action(self):
        mock_output = json.dumps({
            "found": True,
            "target": "Settings icon",
            "box": {"x": 850, "y": 420, "width": 30, "height": 30},
            "confidence": 0.35,
        })
        mock_provider = MockVisionProvider(VisionResult(success=True, summary=mock_output))
        set_vision_provider(mock_provider)

        tool = LocateElementTool()
        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            res = tool.execute(target="Settings icon", min_confidence=0.6)
            assert res.success is False
            assert "low" in res.error or "threshold" in res.error
