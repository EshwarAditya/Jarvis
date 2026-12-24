"""Focused tests for safe desktop input and control layer."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager
from app.tools.input_controller import (
    MockInputBackend,
    get_input_backend,
    set_input_backend,
    WindowsCtypesInputBackend,
)
from app.tools.desktop_input import (
    MouseMoveTool,
    MouseClickTool,
    MouseScrollTool,
    KeyboardTypeTool,
    KeyboardPressKeyTool,
    MAX_TYPE_TEXT_LENGTH,
)
from app.tools.open_application import OpenApplicationTool, APP_ALLOWLIST
from app.tools.list_windows import ListWindowsTool
from app.tools.focus_window import FocusWindowTool
from app.tools.open_folder import OpenFolderTool


@pytest.fixture(autouse=True)
def use_mock_backend():
    mock_be = MockInputBackend(screen_size=(1920, 1080))
    set_input_backend(mock_be)
    yield mock_be
    set_input_backend(None)


def _make_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    for cls in [
        MouseMoveTool,
        MouseClickTool,
        MouseScrollTool,
        KeyboardTypeTool,
        KeyboardPressKeyTool,
        OpenApplicationTool,
        ListWindowsTool,
        FocusWindowTool,
        OpenFolderTool,
    ]:
        reg.register(cls)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr, mem


# ==============================================================================
# 1. Desktop Input Tools: Validation & Execution Tests
# ==============================================================================

class TestMouseMoveTool:
    def test_valid_coordinates(self, use_mock_backend):
        tool = MouseMoveTool()
        assert tool.validate_args({"x": 500, "y": 300}) is True
        res = tool.execute(x=500, y=300)
        assert res.success is True
        assert res.data == {"x": 500, "y": 300, "moved": True}
        assert use_mock_backend.cursor_pos == (500, 300)

    def test_out_of_bounds_rejected(self, use_mock_backend):
        tool = MouseMoveTool()
        # Outside 1920x1080
        assert tool.validate_args({"x": 2500, "y": 500}) is False
        assert tool.validate_args({"x": -10, "y": 500}) is False
        assert tool.validate_args({"x": 500, "y": 1500}) is False
        res = tool.execute(x=2500, y=500)
        assert res.success is False
        assert "outside the screen bounds" in res.error

    def test_malformed_arguments(self):
        tool = MouseMoveTool()
        assert tool.validate_args({"x": "500", "y": "300"}) is False
        assert tool.validate_args({}) is False
        res = tool.execute(x="invalid", y=None)
        assert res.success is False


class TestMouseClickTool:
    def test_default_left_click(self, use_mock_backend):
        tool = MouseClickTool()
        assert tool.validate_args({}) is True
        assert tool.validate_args({"button": "left"}) is True
        res = tool.execute(button="left")
        assert res.success is True
        assert res.data["button"] == "left"
        assert res.data["clicked"] is True
        assert len(use_mock_backend.actions) == 1
        assert use_mock_backend.actions[0]["action"] == "mouse_click"
        assert use_mock_backend.actions[0]["clicks"] == 1

    def test_double_click(self, use_mock_backend):
        tool = MouseClickTool()
        assert tool.validate_args({"button": "double"}) is True
        res = tool.execute(button="double")
        assert res.success is True
        assert res.data["button"] == "double"
        assert use_mock_backend.actions[0]["clicks"] == 2

    def test_right_click(self, use_mock_backend):
        tool = MouseClickTool()
        assert tool.validate_args({"button": "right"}) is True
        res = tool.execute(button="right")
        assert res.success is True
        assert res.data["button"] == "right"
        assert use_mock_backend.actions[0]["button"] == "right"

    def test_click_with_coordinates(self, use_mock_backend):
        tool = MouseClickTool()
        assert tool.validate_args({"button": "left", "x": 100, "y": 200}) is True
        res = tool.execute(button="left", x=100, y=200)
        assert res.success is True
        assert use_mock_backend.cursor_pos == (100, 200)

    def test_invalid_button(self):
        tool = MouseClickTool()
        assert tool.validate_args({"button": "middle_triple"}) is False
        res = tool.execute(button="unsupported")
        assert res.success is False


class TestMouseScrollTool:
    def test_valid_scroll(self, use_mock_backend):
        tool = MouseScrollTool()
        assert tool.validate_args({"amount": 5}) is True
        assert tool.validate_args({"amount": -3}) is True
        res = tool.execute(amount=-3)
        assert res.success is True
        assert res.data["amount"] == -3
        assert res.data["scrolled"] is True
        assert use_mock_backend.actions[0]["clicks"] == -3

    def test_excessive_scroll_rejected(self):
        tool = MouseScrollTool()
        assert tool.validate_args({"amount": 500}) is False
        res = tool.execute(amount=100)
        assert res.success is False


class TestKeyboardTypeTool:
    def test_valid_typing(self, use_mock_backend):
        tool = KeyboardTypeTool()
        assert tool.validate_args({"text": "Hello, world!"}) is True
        res = tool.execute(text="Hello, world!")
        assert res.success is True
        assert res.data["typed"] is True
        assert use_mock_backend.actions[0]["text"] == "Hello, world!"

    def test_max_length_exceeded(self):
        tool = KeyboardTypeTool()
        long_text = "a" * (MAX_TYPE_TEXT_LENGTH + 1)
        assert tool.validate_args({"text": long_text}) is False
        res = tool.execute(text=long_text)
        assert res.success is False
        assert "exceeds maximum" in res.error

    def test_malformed_type_args(self):
        tool = KeyboardTypeTool()
        assert tool.validate_args({"text": 12345}) is False
        res = tool.execute(text=None)
        assert res.success is False


class TestKeyboardPressKeyTool:
    def test_allowlisted_safe_keys(self, use_mock_backend):
        tool = KeyboardPressKeyTool()
        safe_keys = ["enter", "escape", "tab", "backspace", "space", "up", "down", "left", "right"]
        for k in safe_keys:
            assert tool.validate_args({"key": k}) is True
            res = tool.execute(key=k)
            assert res.success is True
            assert res.data["pressed"] is True

    def test_destructive_or_unlisted_key_rejected(self):
        tool = KeyboardPressKeyTool()
        dangerous_keys = ["f4", "ctrl+alt+del", "win", "alt", "cmd", "delete", "shutdown", "format"]
        for k in dangerous_keys:
            assert tool.validate_args({"key": k}) is False
            res = tool.execute(key=k)
            assert res.success is False
            assert "not permitted" in res.error


# ==============================================================================
# 2. Expanded Desktop Tools (open_folder, focus_window, list_windows, apps)
# ==============================================================================

class TestDesktopControlTools:
    def test_expanded_open_application_allowlist(self):
        tool = OpenApplicationTool()
        assert "file explorer" in APP_ALLOWLIST
        assert "browser" in APP_ALLOWLIST
        assert tool.validate_args({"application": "file explorer"}) is True
        assert tool.validate_args({"application": "browser"}) is True
        assert tool.validate_args({"application": "powershell"}) is False

    def test_open_folder_validation(self):
        tool = OpenFolderTool()
        assert tool.validate_args({"folder": "Downloads"}) is True
        assert tool.validate_args({"folder": "Documents"}) is True
        assert tool.validate_args({"folder": ""}) is False
        assert tool.validate_args({"folder": 123}) is False

    @patch("app.tools.open_folder.subprocess.Popen")
    @patch("app.tools.open_folder.platform.system", return_value="Windows")
    def test_open_folder_windows_execution(self, mock_system, mock_popen):
        mock_popen.return_value = MagicMock()
        tool = OpenFolderTool()
        res = tool.execute(folder="Downloads")
        assert res.success is True
        assert res.data["opened"] is True
        assert mock_popen.called
        assert mock_popen.call_args[1].get("shell") is False

    def test_focus_window_allowlist(self):
        tool = FocusWindowTool()
        assert tool.validate_args({"application": "notepad"}) is True
        assert tool.validate_args({"application": "calculator"}) is True
        assert tool.validate_args({"application": "file explorer"}) is True
        assert tool.validate_args({"application": "browser"}) is True
        assert tool.validate_args({"application": "malicious_binary"}) is False

    def test_list_windows_validation(self):
        tool = ListWindowsTool()
        assert tool.validate_args({}) is True
        assert tool.validate_args({"anything": "else"}) is True


# ==============================================================================
# 3. AgentCore Integration & Natural Responses
# ==============================================================================

class TestAgentCoreDesktopInputIntegration:
    @pytest.mark.asyncio
    async def test_mouse_move_natural_response(self, use_mock_backend):
        class FakeProvider:
            name = "fake"
            async def generate(self, messages, *, model, tools=None):
                if len(messages) == 2:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="mouse_move", args={"x": 500, "y": 300}),),
                        model=model,
                    )
                return GenerateResponse(content="Moved the mouse cursor.", tool_calls=(), model=model)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProvider())
        resp = await agent.handle_chat(ChatRequest(message="Move the mouse to 500, 300."))
        assert resp.reply == "Moved the mouse cursor."
        assert use_mock_backend.cursor_pos == (500, 300)

    @pytest.mark.asyncio
    async def test_mouse_click_natural_fallback_on_failed_second_pass(self, use_mock_backend):
        class FakeProviderFailSecond:
            name = "fake"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="mouse_click", args={"button": "left"}),),
                        model=model,
                    )
                raise RuntimeError("Second pass failed")

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProviderFailSecond())
        resp = await agent.handle_chat(ChatRequest(message="Click there."))
        assert resp.reply == "Clicked."
        assert "[Tool result:" not in resp.reply

    @pytest.mark.asyncio
    async def test_keyboard_type_natural_response(self, use_mock_backend):
        class FakeProvider:
            name = "fake"
            async def generate(self, messages, *, model, tools=None):
                if len(messages) == 2:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="keyboard_type", args={"text": "hello world"}),),
                        model=model,
                    )
                return GenerateResponse(content="Typed the text.", tool_calls=(), model=model)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProvider())
        resp = await agent.handle_chat(ChatRequest(message="Type hello world."))
        assert resp.reply == "Typed the text."
        assert use_mock_backend.actions[0]["text"] == "hello world"

    @pytest.mark.asyncio
    async def test_keyboard_press_enter_response(self, use_mock_backend):
        class FakeProvider:
            name = "fake"
            async def generate(self, messages, *, model, tools=None):
                if len(messages) == 2:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="keyboard_press_key", args={"key": "enter"}),),
                        model=model,
                    )
                return GenerateResponse(content="Pressed Enter.", tool_calls=(), model=model)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProvider())
        resp = await agent.handle_chat(ChatRequest(message="Press Enter."))
        assert resp.reply == "Pressed Enter."
        assert use_mock_backend.actions[0]["key"] == "enter"
