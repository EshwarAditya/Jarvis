"""Comprehensive tests for ClickElementTool and full visual interaction flow.

Covers:
- End-to-end "Click the Settings icon" flow:
  1. Capture screen
  2. Send to vision provider
  3. Identify UI element with structured data
  4. Validate coordinates and confidence
  5. Execute mouse click
  6. Return structured result
- Never guess coordinates (rejection on unlocated / low confidence)
- Different click types: left, right, double
- Screen coordinate bounds validation
- Low confidence blocking and clarification
- AgentCore integration with ClickElementTool
"""

import json
import pytest
from unittest.mock import AsyncMock, patch

from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.click_element import ClickElementTool
from app.tools.desktop_input import MouseClickTool, MouseMoveTool
from app.tools.input_controller import (
    MockInputBackend,
    get_input_backend,
    set_input_backend,
)
from app.tools.locate_element import LocateElementTool
from app.tools.manager import ToolManager
from app.tools.registry import ToolRegistry
from app.tools.take_screenshot import TakeScreenshotTool
from app.vision.locate import DEFAULT_MIN_CONFIDENCE
from app.vision.processor import (
    BoundingBox,
    MockVisionProvider,
    UIElement,
    VisionResult,
    set_vision_provider,
)


@pytest.fixture(autouse=True)
def setup_test_environment():
    mock_input = MockInputBackend(screen_size=(1920, 1080))
    set_input_backend(mock_input)
    yield mock_input
    set_input_backend(None)
    set_vision_provider(None)


def _make_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    for cls in [
        ClickElementTool,
        LocateElementTool,
        TakeScreenshotTool,
        MouseMoveTool,
        MouseClickTool,
    ]:
        reg.register(cls)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr, mem, mgr


class TestClickElementTool:
    def test_validation_rules(self):
        tool = ClickElementTool()
        assert tool.name == "click_element"
        assert tool.validate_args({"target": "Settings icon"}) is True
        assert tool.validate_args({"target": "Settings icon", "button": "left"}) is True
        assert tool.validate_args({"target": "Settings icon", "button": "double"}) is True
        assert tool.validate_args({"target": "Settings icon", "button": "right"}) is True
        assert tool.validate_args({"target": "Settings icon", "button": "triple"}) is False
        assert tool.validate_args({"target": ""}) is False
        assert tool.validate_args({}) is False

    def test_successful_click_settings_icon(self, setup_test_environment):
        mock_input = setup_test_environment
        mock_vision_data = json.dumps({
            "found": True,
            "target": "Settings icon",
            "visible_text": "Settings",
            "element_type": "icon",
            "box": {"x": 850, "y": 420, "width": 40, "height": 40},
            "confidence": 0.94,
        })
        set_vision_provider(MockVisionProvider(VisionResult(success=True, summary=mock_vision_data)))

        tool = ClickElementTool()
        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            res = tool.execute(target="Settings icon", button="left")
            assert res.success is True
            assert res.data["clicked"] is True
            assert res.data["target"] == "Settings icon"
            assert res.data["x"] == 870  # 850 + 40/2
            assert res.data["y"] == 440  # 420 + 40/2
            assert res.data["confidence"] == 0.94
            # Verify mock cursor moved to exact coordinates and clicked
            assert mock_input.cursor_pos == (870, 440)
            assert mock_input.actions[-1] == {
                "action": "mouse_click",
                "button": "left",
                "clicks": 1,
                "pos": (870, 440),
            }

    def test_double_click_folder(self, setup_test_environment):
        mock_input = setup_test_environment
        mock_vision_data = json.dumps({
            "found": True,
            "target": "Projects folder",
            "visible_text": "Projects",
            "element_type": "icon",
            "box": {"x": 200, "y": 300, "width": 60, "height": 60},
            "confidence": 0.91,
        })
        set_vision_provider(MockVisionProvider(VisionResult(success=True, summary=mock_vision_data)))

        tool = ClickElementTool()
        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            res = tool.execute(target="Projects folder", button="double")
            assert res.success is True
            assert res.data["button"] == "double"
            assert mock_input.cursor_pos == (230, 330)
            assert mock_input.actions[-1] == {
                "action": "mouse_click",
                "button": "left",
                "clicks": 2,
                "pos": (230, 330),
            }

    def test_right_click_file(self, setup_test_environment):
        mock_input = setup_test_environment
        mock_vision_data = json.dumps({
            "found": True,
            "target": "document.txt",
            "visible_text": "document.txt",
            "element_type": "text",
            "box": {"x": 400, "y": 500, "width": 80, "height": 20},
            "confidence": 0.89,
        })
        set_vision_provider(MockVisionProvider(VisionResult(success=True, summary=mock_vision_data)))

        tool = ClickElementTool()
        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            res = tool.execute(target="document.txt", button="right")
            assert res.success is True
            assert res.data["button"] == "right"
            assert mock_input.cursor_pos == (440, 510)
            assert mock_input.actions[-1] == {
                "action": "mouse_click",
                "button": "right",
                "clicks": 1,
                "pos": (440, 510),
            }

    def test_never_guess_coordinates_when_not_found(self, setup_test_environment):
        mock_input = setup_test_environment
        mock_vision_data = json.dumps({
            "found": False,
            "target": "Blue submit button",
            "confidence": 0.0,
            "clarification_needed": "I couldn't locate the blue submit button on your screen.",
        })
        set_vision_provider(MockVisionProvider(VisionResult(success=True, summary=mock_vision_data)))

        tool = ClickElementTool()
        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            res = tool.execute(target="Blue submit button")
            assert res.success is False
            assert "couldn't locate" in res.error
            # Mouse MUST NOT move or click!
            assert len(mock_input.actions) == 0

    def test_never_guess_coordinates_when_confidence_low(self, setup_test_environment):
        mock_input = setup_test_environment
        mock_vision_data = json.dumps({
            "found": True,
            "target": "Settings icon",
            "box": {"x": 500, "y": 300, "width": 40, "height": 40},
            "confidence": 0.35,  # Too low!
        })
        set_vision_provider(MockVisionProvider(VisionResult(success=True, summary=mock_vision_data)))

        tool = ClickElementTool()
        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            res = tool.execute(target="Settings icon", min_confidence=0.60)
            assert res.success is False
            assert "Could you clarify" in res.error or "threshold" in res.error
            # Must NOT click when confidence is low
            assert len(mock_input.actions) == 0

    def test_coordinates_outside_screen_bounds_blocked(self, setup_test_environment):
        mock_input = setup_test_environment
        mock_vision_data = json.dumps({
            "found": True,
            "target": "Offscreen button",
            "box": {"x": 2500, "y": 1200, "width": 40, "height": 40},
            "confidence": 0.95,
        })
        set_vision_provider(MockVisionProvider(VisionResult(success=True, summary=mock_vision_data)))

        tool = ClickElementTool()
        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            res = tool.execute(target="Offscreen button")
            assert res.success is False
            assert "outside screen bounds" in res.error
            assert len(mock_input.actions) == 0


# ==============================================================================
# 2. AgentCore Integration Flow Test
# ==============================================================================

class TestAgentCoreVisualInteractionFlow:
    @pytest.mark.asyncio
    async def test_hey_titan_click_settings_icon_flow(self, setup_test_environment):
        """Test full request flow:
        User: 'Hey TITAN, click the Settings icon.'
        ? Model decides click_element(target='Settings icon')
        ? Executes visual localization and validated mouse click
        ? Returns voice-friendly natural feedback: 'Clicked Settings icon.'
        """
        mock_input = setup_test_environment
        mock_vision_data = json.dumps({
            "found": True,
            "target": "Settings icon",
            "visible_text": "Settings",
            "element_type": "icon",
            "box": {"x": 850, "y": 420, "width": 30, "height": 30},
            "confidence": 0.94,
        })
        set_vision_provider(MockVisionProvider(VisionResult(success=True, summary=mock_vision_data)))

        fake_provider = AsyncMock()
        fake_provider.name = "mock_provider"
        # Model returns tool call for click_element
        first_resp = GenerateResponse(
            content="",
            tool_calls=(ToolCall(name="click_element", args={"target": "Settings icon", "button": "left"}),),
        )
        fake_provider.generate.return_value = first_resp

        agent, conv_mgr, _, _ = _make_agent(fake_provider)

        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            resp = await agent.handle_chat(
                ChatRequest(message="Hey TITAN, click the Settings icon.")
            )

        assert "Clicked Settings icon." in resp.reply
        assert mock_input.cursor_pos == (865, 435)
        assert len(mock_input.actions) == 2
        assert mock_input.actions[0] == {"action": "mouse_move", "x": 865, "y": 435}
        assert mock_input.actions[1] == {"action": "mouse_click", "button": "left", "clicks": 1, "pos": (865, 435)}
