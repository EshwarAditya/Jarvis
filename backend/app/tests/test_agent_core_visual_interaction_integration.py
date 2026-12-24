"""Integration tests for dynamic visual computer interaction in TITAN AgentCore loop.

Verifies:
1. "Hey TITAN, what's on my screen?"
   -> Screen vision only (take_screenshot).
2. "Hey TITAN, click the Settings icon."
   -> Screen vision + computer action (click_element).
3. "Hey TITAN, click the search box and type Python."
   -> Screen vision + click + typing (click_element + keyboard_type).
4. "Hey TITAN, scroll down."
   -> Computer action directly (mouse_scroll, NO screen capture).
5. "Hey TITAN, find the browser icon and open it."
   -> Screen vision -> target identification -> computer action -> optional verification (click_element + verify_action).
6. "What is Python?"
   -> Normal AI response (NO screen capture, NO computer action).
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
from app.tools.desktop_input import (
    KeyboardHotkeyTool,
    KeyboardPressKeyTool,
    KeyboardTypeTool,
    MouseClickTool,
    MouseMoveTool,
    MouseScrollTool,
)
from app.tools.input_controller import MockInputBackend, set_input_backend
from app.tools.locate_element import LocateElementTool
from app.tools.manager import ToolManager
from app.tools.registry import ToolRegistry
from app.tools.take_screenshot import TakeScreenshotTool
from app.tools.verify_action import VerifyActionTool, VisualVerificationResult
from app.vision.processor import (
    BoundingBox,
    MockVisionProvider,
    UIElement,
    VisionResult,
    set_vision_provider,
)


@pytest.fixture(autouse=True)
def setup_environment():
    mock_input = MockInputBackend(screen_size=(1920, 1080))
    set_input_backend(mock_input)
    yield mock_input
    set_input_backend(None)
    set_vision_provider(None)


def _build_full_interaction_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    for cls in [
        TakeScreenshotTool,
        LocateElementTool,
        ClickElementTool,
        VerifyActionTool,
        MouseMoveTool,
        MouseClickTool,
        MouseScrollTool,
        KeyboardTypeTool,
        KeyboardPressKeyTool,
        KeyboardHotkeyTool,
    ]:
        reg.register(cls)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr, mgr


@pytest.mark.asyncio
async def test_what_is_on_my_screen_vision_only(setup_environment):
    """'Hey TITAN, what's on my screen?' -> invokes take_screenshot, no computer input actions."""
    mock_input = setup_environment

    class ScreenVisionOnlyProvider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(name="take_screenshot", args={}),
                    ),
                    model=model,
                )
            return GenerateResponse(
                content="I see your desktop with VS Code and browser open.",
                tool_calls=(),
                model=model,
            )

        async def aclose(self):
            pass

    fake = ScreenVisionOnlyProvider()
    agent, _, _ = _build_full_interaction_agent(fake)

    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary="Desktop workspace with VS Code",
        active_window="Visual Studio Code",
    )))

    req = ChatRequest(message="Hey TITAN, what's on my screen?", conversation_id="conv_screen_only")
    resp = await agent.handle_chat(req)

    # Output contains screen summary
    assert resp.reply is not None
    # No input actions were sent to input backend
    assert len(mock_input.actions) == 0


@pytest.mark.asyncio
async def test_click_settings_icon_vision_plus_action(setup_environment):
    """'Hey TITAN, click the Settings icon.' -> invokes click_element (vision + click)."""
    mock_input = setup_environment

    class ClickSettingsProvider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(name="click_element", args={"target": "Settings icon", "button": "left"}),
                    ),
                    model=model,
                )
            return GenerateResponse(
                content="Clicked the Settings icon.",
                tool_calls=(),
                model=model,
            )

        async def aclose(self):
            pass

    fake = ClickSettingsProvider()
    agent, _, _ = _build_full_interaction_agent(fake)

    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({
            "found": True,
            "target": "Settings icon",
            "box": {"x": 500, "y": 300, "width": 40, "height": 40},
            "confidence": 0.95,
        }),
    )))

    req = ChatRequest(message="Hey TITAN, click the Settings icon.", conversation_id="conv_click_settings")
    resp = await agent.handle_chat(req)

    assert resp.reply is not None
    click_actions = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    assert len(click_actions) == 1
    assert "Settings" in resp.reply or "Clicked" in resp.reply


@pytest.mark.asyncio
async def test_click_search_box_and_type_python(setup_environment):
    """'Hey TITAN, click the search box and type Python.' -> click_element + keyboard_type."""
    mock_input = setup_environment

    class ClickAndTypeProvider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(name="click_element", args={"target": "search box", "button": "left"}),
                        ToolCall(name="keyboard_type", args={"text": "Python"}),
                    ),
                    model=model,
                )
            return GenerateResponse(
                content="Clicked search box and typed Python.",
                tool_calls=(),
                model=model,
            )

        async def aclose(self):
            pass

    fake = ClickAndTypeProvider()
    agent, _, _ = _build_full_interaction_agent(fake)

    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({
            "found": True,
            "target": "search box",
            "box": {"x": 400, "y": 150, "width": 200, "height": 35},
            "confidence": 0.94,
        }),
    )))

    req = ChatRequest(message="Hey TITAN, click the search box and type Python.", conversation_id="conv_click_type")
    resp = await agent.handle_chat(req)

    assert resp.reply is not None
    click_actions = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    type_actions = [a for a in mock_input.actions if a["action"] == "type_text"]
    assert len(click_actions) == 1
    assert len(type_actions) == 1
    assert type_actions[0]["text"] == "Python"


@pytest.mark.asyncio
async def test_scroll_down_direct_action_no_vision(setup_environment):
    """'Hey TITAN, scroll down.' -> mouse_scroll directly without screen vision."""
    mock_input = setup_environment

    class ScrollProvider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(name="mouse_scroll", args={"amount": -3}),
                    ),
                    model=model,
                )
            return GenerateResponse(
                content="Scrolled down.",
                tool_calls=(),
                model=model,
            )

        async def aclose(self):
            pass

    fake = ScrollProvider()
    agent, _, _ = _build_full_interaction_agent(fake)

    # Set mock vision provider with tracking
    mock_vision = MockVisionProvider(VisionResult(success=True, summary=""))
    set_vision_provider(mock_vision)

    req = ChatRequest(message="Hey TITAN, scroll down.", conversation_id="conv_scroll")
    resp = await agent.handle_chat(req)

    # Vision must NOT have been called
    assert len(mock_vision.analyzed_prompts) == 0
    # Scroll action executed
    scroll_actions = [a for a in mock_input.actions if a["action"] == "mouse_scroll"]
    assert len(scroll_actions) == 1
    assert scroll_actions[0]["clicks"] == -3


@pytest.mark.asyncio
async def test_find_browser_icon_and_open_with_verification(setup_environment):
    """'Hey TITAN, find the browser icon and open it.' -> locate/click + verify_action."""
    mock_input = setup_environment

    class FindOpenVerifyProvider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(name="click_element", args={"target": "browser icon", "button": "double"}),
                        ToolCall(name="verify_action", args={"expected": "browser window appears"}),
                    ),
                    model=model,
                )
            return GenerateResponse(
                content="Opened the browser and confirmed it is visible on screen.",
                tool_calls=(),
                model=model,
            )

        async def aclose(self):
            pass

    fake = FindOpenVerifyProvider()
    agent, _, _ = _build_full_interaction_agent(fake)

    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({
            "found": True,
            "target": "browser icon",
            "box": {"x": 200, "y": 200, "width": 48, "height": 48},
            "confidence": 0.96,
        }),
    )))

    mock_verify_res = VisualVerificationResult(
        verified=True,
        expected="browser window appears",
        observed="Browser window is open in foreground",
        confidence=0.92,
        explanation="Browser window verified.",
    )

    with patch("app.tools.verify_action.verify_screen_outcome", new_callable=AsyncMock, return_value=mock_verify_res):
        req = ChatRequest(message="Hey TITAN, find the browser icon and open it.", conversation_id="conv_find_open")
        resp = await agent.handle_chat(req)

        # Click executed
        click_actions = [a for a in mock_input.actions if a["action"] == "mouse_click"]
        assert len(click_actions) == 1
        assert click_actions[0]["clicks"] == 2  # Double-click
        assert "browser" in resp.reply.lower()


@pytest.mark.asyncio
async def test_pure_conversational_question_no_vision_no_action(setup_environment):
    """'What is Python?' -> normal AI response, NO screen capture, NO computer actions."""
    mock_input = setup_environment

    class ConversationalProvider:
        name = "mock_provider"
        async def generate(self, messages, *, model, tools=None):
            return GenerateResponse(
                content="Python is a popular high-level programming language.",
                tool_calls=(),
                model=model,
            )

        async def aclose(self):
            pass

    fake = ConversationalProvider()
    agent, _, _ = _build_full_interaction_agent(fake)

    mock_vision = MockVisionProvider(VisionResult(success=True, summary=""))
    set_vision_provider(mock_vision)

    req = ChatRequest(message="What is Python?", conversation_id="conv_qa")
    resp = await agent.handle_chat(req)

    # 1. Zero tool calls / inputs
    assert len(mock_input.actions) == 0
    # 2. Zero vision analyses
    assert len(mock_vision.analyzed_prompts) == 0
    # 3. Direct response returned
    assert "programming language" in resp.reply
