"""Focused integration tests for multi-action and direct computer interaction flows.

Tests:
1. "Hey TITAN, click the search box and type Python."
   ? Multi-tool flow: click_element(target="search box") + keyboard_type(text="Python")
2. "Hey TITAN, type hello world."
   ? Direct computer-action tool: keyboard_type(text="hello world") without visual capture
3. "Hey TITAN, press Enter."
   ? Direct computer-action tool: keyboard_press_key(key="enter")
4. "Hey TITAN, scroll down."
   ? Direct computer-action tool: mouse_scroll(amount=-3)
5. "Hey TITAN, press Ctrl+L."
   ? Direct computer-action tool: keyboard_hotkey(keys=["ctrl", "l"])
6. Ordinary questions do NOT trigger screen capture or computer-action tools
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
from app.tools.input_controller import (
    MockInputBackend,
    get_input_backend,
    set_input_backend,
)
from app.tools.locate_element import LocateElementTool
from app.tools.manager import ToolManager
from app.tools.registry import ToolRegistry
from app.tools.take_screenshot import TakeScreenshotTool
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
        MouseScrollTool,
        KeyboardTypeTool,
        KeyboardPressKeyTool,
        KeyboardHotkeyTool,
    ]:
        reg.register(cls)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr, mem, mgr


class TestMultiActionAndDirectInteraction:
    @pytest.mark.asyncio
    async def test_click_search_box_and_type_python(self, setup_test_environment):
        """Visual target + keyboard typing:
        User: 'Hey TITAN, click the search box and type Python.'
        ? Model calls click_element(target='search box') then keyboard_type(text='Python')
        """
        mock_input = setup_test_environment
        mock_vision = json.dumps({
            "found": True,
            "target": "search box",
            "visible_text": "Search...",
            "element_type": "input_field",
            "box": {"x": 400, "y": 150, "width": 300, "height": 40},
            "confidence": 0.96,
        })
        set_vision_provider(MockVisionProvider(VisionResult(success=True, summary=mock_vision)))

        class MultiStepFakeProvider:
            name = "mock_provider"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    # First turn: model requests click_element and keyboard_type
                    return GenerateResponse(
                        content="",
                        tool_calls=(
                            ToolCall(name="click_element", args={"target": "search box", "button": "left"}),
                            ToolCall(name="keyboard_type", args={"text": "Python"}),
                        ),
                        model=model,
                    )
                # Second turn: summary after tools executed
                return GenerateResponse(
                    content="Clicked the search box and typed Python.",
                    tool_calls=(),
                    model=model,
                )

            async def aclose(self):
                pass

        agent, _, _, _ = _make_agent(MultiStepFakeProvider())

        with patch("app.vision.locate._capture_screen_base64", return_value=(True, "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", 1920, 1080, None)):
            resp = await agent.handle_chat(
                ChatRequest(message="Hey TITAN, click the search box and type Python.")
            )

        assert "Clicked" in resp.reply or "Python" in resp.reply
        # Verify visual click coordinates and typed action
        assert mock_input.cursor_pos == (550, 170)
        assert any(a.get("action") == "mouse_click" and a.get("pos") == (550, 170) for a in mock_input.actions)
        assert any(a.get("action") == "type_text" and a.get("text") == "Python" for a in mock_input.actions)

    @pytest.mark.asyncio
    async def test_direct_type_hello_world_no_vision(self, setup_test_environment):
        """Direct action:
        User: 'Hey TITAN, type hello world.'
        ? Model directly dispatches keyboard_type without screenshot capture
        """
        mock_input = setup_test_environment
        screen_captured = False

        def fake_capture(*args, **kwargs):
            nonlocal screen_captured
            screen_captured = True
            return (True, "fake_img", 1920, 1080, None)

        fake_provider = AsyncMock()
        fake_provider.name = "mock_provider"
        fake_provider.generate.return_value = GenerateResponse(
            content="",
            tool_calls=(ToolCall(name="keyboard_type", args={"text": "hello world"}),),
        )

        agent, _, _, _ = _make_agent(fake_provider)

        with patch("app.tools.take_screenshot._capture_screen_base64", side_effect=fake_capture):
            resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, type hello world."))

        assert "Typed" in resp.reply
        assert screen_captured is False  # ZERO screen capture
        assert mock_input.actions[-1] == {"action": "type_text", "text": "hello world"}

    @pytest.mark.asyncio
    async def test_direct_press_enter_no_vision(self, setup_test_environment):
        """Direct action:
        User: 'Hey TITAN, press Enter.'
        ? keyboard_press_key(key='enter')
        """
        mock_input = setup_test_environment
        fake_provider = AsyncMock()
        fake_provider.name = "mock_provider"
        fake_provider.generate.return_value = GenerateResponse(
            content="",
            tool_calls=(ToolCall(name="keyboard_press_key", args={"key": "enter"}),),
        )

        agent, _, _, _ = _make_agent(fake_provider)
        resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, press Enter."))

        assert "Pressed Enter." in resp.reply
        assert mock_input.actions[-1] == {"action": "press_key", "key": "enter"}

    @pytest.mark.asyncio
    async def test_direct_scroll_down_no_vision(self, setup_test_environment):
        """Direct action:
        User: 'Hey TITAN, scroll down.'
        ? mouse_scroll(amount=-3)
        """
        mock_input = setup_test_environment
        fake_provider = AsyncMock()
        fake_provider.name = "mock_provider"
        fake_provider.generate.return_value = GenerateResponse(
            content="",
            tool_calls=(ToolCall(name="mouse_scroll", args={"amount": -3}),),
        )

        agent, _, _, _ = _make_agent(fake_provider)
        resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, scroll down."))

        assert "Scrolled." in resp.reply
        assert mock_input.actions[-1] == {"action": "mouse_scroll", "clicks": -3}

    @pytest.mark.asyncio
    async def test_direct_press_ctrl_l_shortcut(self, setup_test_environment):
        """Direct shortcut:
        User: 'Hey TITAN, press Ctrl+L.'
        ? keyboard_hotkey(keys=['ctrl', 'l'])
        """
        mock_input = setup_test_environment
        fake_provider = AsyncMock()
        fake_provider.name = "mock_provider"
        fake_provider.generate.return_value = GenerateResponse(
            content="",
            tool_calls=(ToolCall(name="keyboard_hotkey", args={"keys": ["ctrl", "l"]}),),
        )

        agent, _, _, _ = _make_agent(fake_provider)
        resp = await agent.handle_chat(ChatRequest(message="Hey TITAN, press Ctrl+L."))

        assert "Pressed shortcut CTRL+L." in resp.reply
        assert mock_input.actions[-1] == {"action": "hotkey", "keys": ["ctrl", "l"]}

    @pytest.mark.asyncio
    async def test_ordinary_conversation_does_not_trigger_screen_or_tools(self, setup_test_environment):
        """Ordinary conversational questions:
        User: 'What is the capital of France?'
        ? Text generation with zero tool calls and zero screen captures
        """
        mock_input = setup_test_environment
        fake_provider = AsyncMock()
        fake_provider.name = "mock_provider"
        fake_provider.generate.return_value = GenerateResponse(
            content="The capital of France is Paris.",
            tool_calls=(),
        )

        agent, _, _, _ = _make_agent(fake_provider)
        resp = await agent.handle_chat(ChatRequest(message="What is the capital of France?"))

        assert "Paris" in resp.reply
        assert len(mock_input.actions) == 0
