"""Focused tests for Phase 7B: Safe Desktop State Awareness (desktop_status tool)."""

import pytest
from unittest.mock import MagicMock, patch

from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager
from app.tools.desktop_status import DesktopStatusTool, DESKTOP_ALLOWLIST_PROCESSES


def _make_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    reg.register(DesktopStatusTool)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr


class TestDesktopStatusTool:
    # ------------------------------------------------------------------
    # 1. Validation & Schema Tests
    # ------------------------------------------------------------------
    def test_schema_and_allowlist_validation(self):
        tool = DesktopStatusTool()
        assert tool.validate_args({}) is True
        assert tool.validate_args({"application": "notepad"}) is True
        assert tool.validate_args({"application": "calculator"}) is True
        assert tool.validate_args({"application": "paint"}) is True
        assert tool.validate_args({"application": "terminal"}) is True
        assert tool.validate_args({"application": "task_manager"}) is True

        # Unallowlisted / malicious process names rejected
        assert tool.validate_args({"application": "powershell"}) is False
        assert tool.validate_args({"application": "powershell.exe"}) is False
        assert tool.validate_args({"application": "cmd /c dir"}) is False
        assert tool.validate_args({"application": "system32"}) is False
        assert tool.validate_args({"application": ""}) is False
        assert tool.validate_args({"bad_key": "val"}) is False

    # ------------------------------------------------------------------
    # 2. Querying Specific Running vs Non-Running Applications
    # ------------------------------------------------------------------
    def test_specific_app_running(self):
        tool = DesktopStatusTool()
        with patch("app.tools.desktop_status._get_running_process_names", return_value={"notepad.exe", "explorer.exe"}):
            res = tool.execute(application="notepad")
            assert res.success is True
            assert res.data["application"] == "notepad"
            assert res.data["is_running"] is True
            assert res.data["display_name"] == "Notepad"

    def test_specific_app_not_running(self):
        tool = DesktopStatusTool()
        with patch("app.tools.desktop_status._get_running_process_names", return_value={"notepad.exe", "explorer.exe"}):
            res = tool.execute(application="calculator")
            assert res.success is True
            assert res.data["application"] == "calculator"
            assert res.data["is_running"] is False

    # ------------------------------------------------------------------
    # 3. Querying General Desktop Status / Running Apps List
    # ------------------------------------------------------------------
    def test_general_running_apps_query(self):
        tool = DesktopStatusTool()
        with patch("app.tools.desktop_status._get_running_process_names", return_value={"notepad.exe", "calc.exe", "systemsettings.exe", "unrelated_secret_proc.exe"}):
            res = tool.execute()
            assert res.success is True
            apps = res.data["running_applications"]
            assert "Notepad" in apps
            assert "Calculator" in apps
            assert "Settings" in apps
            # Strictly ensure non-allowlisted / internal process names are NOT exposed
            assert "unrelated_secret_proc.exe" not in apps
            assert "Unrelated Secret Proc" not in apps

    # ------------------------------------------------------------------
    # 4. AgentCore Integration & Natural Responses
    # ------------------------------------------------------------------
    @pytest.mark.asyncio
    async def test_agent_core_natural_response_app_running(self):
        class FakeProviderRunning:
            name = "fake"
            calls = 0
            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="desktop_status", args={"application": "notepad"}),),
                        model=model,
                    )
                return GenerateResponse(content="Yes, Notepad is running.", tool_calls=(), model=model)
            async def aclose(self): pass

        agent, _ = _make_agent(FakeProviderRunning())
        with patch("app.tools.desktop_status._get_running_process_names", return_value={"notepad.exe"}):
            resp = await agent.handle_chat(ChatRequest(message="Is Notepad running?"))
            assert "Notepad is running" in resp.reply
            assert "[Tool result:" not in resp.reply

    @pytest.mark.asyncio
    async def test_agent_core_natural_response_app_not_running(self):
        class FakeProviderNotRunning:
            name = "fake"
            calls = 0
            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="desktop_status", args={"application": "calculator"}),),
                        model=model,
                    )
                return GenerateResponse(content="Calculator doesn't appear to be running.", tool_calls=(), model=model)
            async def aclose(self): pass

        agent, _ = _make_agent(FakeProviderNotRunning())
        with patch("app.tools.desktop_status._get_running_process_names", return_value={"notepad.exe"}):
            resp = await agent.handle_chat(ChatRequest(message="Is Calculator open?"))
            assert "Calculator doesn't appear to be running" in resp.reply
            assert "[Tool result:" not in resp.reply
