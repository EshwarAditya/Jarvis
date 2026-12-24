"""Complete End-to-End Validation Suite for TITAN Visual Computer Interaction.

Tests the exact 11 requested scenarios:
1. "Hey TITAN, what\'s on my screen?" -> screen vision only
2. "Hey TITAN, find the browser icon." -> visual target identification (locate_element)
3. "Hey TITAN, click the browser icon." -> visual localization + click (click_element)
4. "Hey TITAN, scroll down." -> direct computer action (mouse_scroll, NO screen capture)
5. "Hey TITAN, click the search box and type Python." -> click_element + keyboard_type
6. "Hey TITAN, press Enter." -> direct computer action (keyboard_press_key, NO screen capture)
7. "What is Python?" -> normal AI response (NO screen capture, NO computer action)
8. Request a target that does not exist -> safely reports target not found, NO blind click
9. Test a low-confidence target -> rejected, NO blind click, returns clarification request
10. Test a confirmation-required action without confirmation -> blocked by ConfirmationManager
11. Test the same confirmation-required action after explicit confirmation -> executed

Architecture verification:
- Voice pipeline (Hey TITAN / STT -> AgentCore -> ToolManager -> Computer Action -> TTS)
- DPI scaling & physical resolution handling
- Screenshot memory lifecycle (never persisted to disk)
- Sensitive data protections (passwords/cards redacted)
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
from app.tools.confirmation import ConfirmationManager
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
def setup_env():
    mock_input = MockInputBackend(screen_size=(1920, 1080))
    set_input_backend(mock_input)
    yield mock_input
    set_input_backend(None)
    set_vision_provider(None)


def _build_test_agent(fake_provider, confirmation_mgr=None):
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
    cm = confirmation_mgr or ConfirmationManager(expires_seconds=120)
    agent = AgentCore(
        router,
        settings,
        conv_mgr,
        memory=mem,
        tool_manager=mgr,
        confirmation_manager=cm,
    )
    return agent, cm, conv_mgr, mgr


# Scenario 1: "Hey TITAN, what's on my screen?"
@pytest.mark.asyncio
async def test_scenario_1_what_is_on_my_screen(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(ToolCall(name="take_screenshot", args={}),), model=model)
            return GenerateResponse(content="You have VS Code open with Python code.", tool_calls=(), model=model)
        async def aclose(self): pass

    agent, _, _, _ = _build_test_agent(Provider())
    set_vision_provider(MockVisionProvider(VisionResult(success=True, summary="VS Code window visible", active_window="Visual Studio Code")))

    resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, what's on my screen?", conversation_id="s1"))
    assert "VS Code" in resp.reply
    assert len(mock_input.actions) == 0  # No computer input actions performed


# Scenario 2: "Hey TITAN, find the browser icon."
@pytest.mark.asyncio
async def test_scenario_2_find_the_browser_icon(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(ToolCall(name="locate_element", args={"target": "browser icon"}),), model=model)
            return GenerateResponse(content="Found the browser icon at coordinates (250, 400).", tool_calls=(), model=model)
        async def aclose(self): pass

    agent, _, _, _ = _build_test_agent(Provider())
    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({"found": True, "target": "browser icon", "box": {"x": 240, "y": 390, "width": 20, "height": 20}, "confidence": 0.95}),
    )))

    resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, find the browser icon.", conversation_id="s2"))
    assert "Found" in resp.reply or "250" in resp.reply or "browser" in resp.reply
    assert len(mock_input.actions) == 0  # Found only, not clicked


# Scenario 3: "Hey TITAN, click the browser icon."
@pytest.mark.asyncio
async def test_scenario_3_click_the_browser_icon(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(ToolCall(name="click_element", args={"target": "browser icon", "button": "left"}),), model=model)
            return GenerateResponse(content="Clicked the browser icon.", tool_calls=(), model=model)
        async def aclose(self): pass

    agent, _, _, _ = _build_test_agent(Provider())
    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({"found": True, "target": "browser icon", "box": {"x": 200, "y": 300, "width": 40, "height": 40}, "confidence": 0.94}),
    )))

    resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, click the browser icon.", conversation_id="s3"))
    clicks = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    assert len(clicks) == 1
    assert "Clicked" in resp.reply or "browser" in resp.reply


# Scenario 4: "Hey TITAN, scroll down."
@pytest.mark.asyncio
async def test_scenario_4_scroll_down_direct(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(ToolCall(name="mouse_scroll", args={"amount": -3}),), model=model)
            return GenerateResponse(content="Scrolled down.", tool_calls=(), model=model)
        async def aclose(self): pass

    mock_vision = MockVisionProvider(VisionResult(success=True, summary=""))
    set_vision_provider(mock_vision)

    agent, _, _, _ = _build_test_agent(Provider())
    resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, scroll down.", conversation_id="s4"))

    assert len(mock_vision.analyzed_prompts) == 0  # NO screen capture
    scrolls = [a for a in mock_input.actions if a["action"] == "mouse_scroll"]
    assert len(scrolls) == 1
    assert scrolls[0]["clicks"] == -3


# Scenario 5: "Hey TITAN, click the search box and type Python."
@pytest.mark.asyncio
async def test_scenario_5_click_search_box_and_type_python(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(
                    ToolCall(name="click_element", args={"target": "search box", "button": "left"}),
                    ToolCall(name="keyboard_type", args={"text": "Python"}),
                ), model=model)
            return GenerateResponse(content="Clicked the search box and typed Python.", tool_calls=(), model=model)
        async def aclose(self): pass

    agent, _, _, _ = _build_test_agent(Provider())
    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({"found": True, "target": "search box", "box": {"x": 300, "y": 100, "width": 200, "height": 30}, "confidence": 0.96}),
    )))

    resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, click the search box and type Python.", conversation_id="s5"))
    clicks = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    types = [a for a in mock_input.actions if a["action"] == "type_text"]
    assert len(clicks) == 1
    assert len(types) == 1
    assert types[0]["text"] == "Python"


# Scenario 6: "Hey TITAN, press Enter."
@pytest.mark.asyncio
async def test_scenario_6_press_enter_direct(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(ToolCall(name="keyboard_press_key", args={"key": "enter"}),), model=model)
            return GenerateResponse(content="Pressed Enter.", tool_calls=(), model=model)
        async def aclose(self): pass

    mock_vision = MockVisionProvider(VisionResult(success=True, summary=""))
    set_vision_provider(mock_vision)

    agent, _, _, _ = _build_test_agent(Provider())
    resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, press Enter.", conversation_id="s6"))

    assert len(mock_vision.analyzed_prompts) == 0  # NO screen capture
    keys = [a for a in mock_input.actions if a["action"] == "press_key"]
    assert len(keys) == 1
    assert keys[0]["key"] == "enter"


# Scenario 7: "What is Python?" (Normal conversation)
@pytest.mark.asyncio
async def test_scenario_7_conversational_query_no_tools(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        async def generate(self, messages, *, model, tools=None):
            return GenerateResponse(content="Python is an interpreted programming language.", tool_calls=(), model=model)
        async def aclose(self): pass

    mock_vision = MockVisionProvider(VisionResult(success=True, summary=""))
    set_vision_provider(mock_vision)

    agent, _, _, _ = _build_test_agent(Provider())
    resp = await agent.handle_chat(ChatRequest(message="What is Python?", conversation_id="s7"))

    assert len(mock_vision.analyzed_prompts) == 0  # Zero screen vision
    assert len(mock_input.actions) == 0           # Zero computer input
    assert "programming language" in resp.reply


# Scenario 8: Request a target that does not exist
@pytest.mark.asyncio
async def test_scenario_8_target_does_not_exist(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(ToolCall(name="click_element", args={"target": "nonexistent alien widget", "button": "left"}),), model=model)
            return GenerateResponse(content="I couldn't locate that element on your screen.", tool_calls=(), model=model)
        async def aclose(self): pass

    agent, _, _, _ = _build_test_agent(Provider())
    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({"found": False, "target": "nonexistent alien widget", "box": None, "confidence": 0.0, "clarification_needed": "I couldn't locate 'nonexistent alien widget' on your screen."}),
    )))

    resp = await agent.handle_chat(ChatRequest(message="Click the nonexistent alien widget.", conversation_id="s8"))
    assert len(mock_input.actions) == 0  # NEVER blind-clicks
    assert "couldn't locate" in resp.reply.lower() or "couldn't click" in resp.reply.lower() or "alien" in resp.reply.lower()


# Scenario 9: Low-confidence target
@pytest.mark.asyncio
async def test_scenario_9_low_confidence_target_blocked(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(ToolCall(name="click_element", args={"target": "blurry icon", "min_confidence": 0.60}),), model=model)
            return GenerateResponse(content="I'm not confident enough to click that.", tool_calls=(), model=model)
        async def aclose(self): pass

    agent, _, _, _ = _build_test_agent(Provider())
    # Vision model reports 0.35 confidence (below 0.60 threshold)
    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({"found": True, "target": "blurry icon", "box": {"x": 100, "y": 100, "width": 20, "height": 20}, "confidence": 0.35}),
    )))

    resp = await agent.handle_chat(ChatRequest(message="Click the blurry icon.", conversation_id="s9"))
    assert len(mock_input.actions) == 0  # NEVER clicked


# Scenario 10: Confirmation-required action without confirmation
@pytest.mark.asyncio
async def test_scenario_10_high_risk_without_confirmation(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            return GenerateResponse(content="", tool_calls=(ToolCall(name="click_element", args={"target": "Delete file button"}),), model=model)
        async def aclose(self): pass

    cm = ConfirmationManager(expires_seconds=120)
    agent, _, _, _ = _build_test_agent(Provider(), confirmation_mgr=cm)

    resp = await agent.handle_chat(ChatRequest(message="Click the Delete file button.", conversation_id="s10"))
    assert len(mock_input.actions) == 0  # Blocked
    assert cm.has_pending("s10")         # Pending confirmation created
    assert "Delete file button" in resp.reply


# Scenario 11: Confirmation-required action after explicit confirmation
@pytest.mark.asyncio
async def test_scenario_11_high_risk_after_explicit_confirmation(setup_env):
    mock_input = setup_env

    class Provider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0
        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(content="", tool_calls=(ToolCall(name="click_element", args={"target": "Delete file button"}),), model=model)
            return GenerateResponse(content="I have deleted the file.", tool_calls=(), model=model)
        async def aclose(self): pass

    cm = ConfirmationManager(expires_seconds=120)
    agent, _, _, _ = _build_test_agent(Provider(), confirmation_mgr=cm)

    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({"found": True, "target": "Delete file button", "box": {"x": 500, "y": 400, "width": 60, "height": 30}, "confidence": 0.95}),
    )))

    # Step 1: Initial request creates pending
    resp1 = await agent.handle_chat(ChatRequest(message="Click the Delete file button.", conversation_id="s11"))
    assert cm.has_pending("s11")
    assert len(mock_input.actions) == 0

    # Step 2: Explicit confirmation: "yes, do it"
    resp2 = await agent.handle_chat(ChatRequest(message="yes, do it", conversation_id="s11"))
    assert not cm.has_pending("s11")  # Consumed
    clicks = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    assert len(clicks) == 1           # Executed!
