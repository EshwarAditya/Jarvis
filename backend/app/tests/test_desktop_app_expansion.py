"""Focused tests for Phase 7A: Expanded Safe Desktop App Control."""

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
from app.tools.open_application import OpenApplicationTool, APP_ALLOWLIST, _resolve_windows_command


def _make_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    reg.register(OpenApplicationTool)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr


class TestExpandedDesktopAppControl:
    # ------------------------------------------------------------------
    # 1. Allowlist Validation & Aliases
    # ------------------------------------------------------------------
    def test_all_expanded_applications_and_aliases_allowed(self):
        tool = OpenApplicationTool()
        # Calculator
        assert tool.validate_args({"application": "calculator"}) is True
        assert tool.validate_args({"application": "calc"}) is True
        # Notepad
        assert tool.validate_args({"application": "notepad"}) is True
        assert tool.validate_args({"application": "text editor"}) is True
        assert tool.validate_args({"application": "editor"}) is True
        # Paint
        assert tool.validate_args({"application": "paint"}) is True
        assert tool.validate_args({"application": "mspaint"}) is True
        # File Explorer
        assert tool.validate_args({"application": "file explorer"}) is True
        assert tool.validate_args({"application": "file_explorer"}) is True
        assert tool.validate_args({"application": "explorer"}) is True
        # Settings
        assert tool.validate_args({"application": "settings"}) is True
        assert tool.validate_args({"application": "system settings"}) is True
        # Task Manager
        assert tool.validate_args({"application": "task manager"}) is True
        assert tool.validate_args({"application": "task_manager"}) is True
        assert tool.validate_args({"application": "taskmgr"}) is True
        # Browser
        assert tool.validate_args({"application": "browser"}) is True
        assert tool.validate_args({"application": "edge"}) is True
        assert tool.validate_args({"application": "chrome"}) is True
        assert tool.validate_args({"application": "firefox"}) is True
        # Terminal
        assert tool.validate_args({"application": "terminal"}) is True
        assert tool.validate_args({"application": "windows terminal"}) is True
        assert tool.validate_args({"application": "console"}) is True

    def test_unallowlisted_applications_rejected(self):
        tool = OpenApplicationTool()
        assert tool.validate_args({"application": "powershell"}) is False
        assert tool.validate_args({"application": "powershell.exe"}) is False
        assert tool.validate_args({"application": "cmd /c dir"}) is False
        assert tool.validate_args({"application": "bash"}) is False
        assert tool.validate_args({"application": "regedit"}) is False
        assert tool.validate_args({"application": "rm -rf /"}) is False
        assert tool.validate_args({"application": "C:\\malicious\\script.bat"}) is False
        assert tool.validate_args({"application": ""}) is False
        assert tool.validate_args({}) is False

    # ------------------------------------------------------------------
    # 2. Windows Executable Resolution
    # ------------------------------------------------------------------
    def test_windows_command_resolution_for_all_apps(self):
        for app in ["calculator", "notepad", "paint", "file explorer", "settings", "task manager", "terminal", "browser"]:
            cmds = _resolve_windows_command(app)
            assert len(cmds) > 0, f"No commands resolved for allowlisted app '{app}'"

    # ------------------------------------------------------------------
    # 3. Execution, Shell=False, and Result Structuring
    # ------------------------------------------------------------------
    @patch("app.tools.open_application.subprocess.Popen")
    @patch("app.tools.open_application.platform.system", return_value="Windows")
    def test_successful_launch_dispatches_with_shell_false(self, mock_sys, mock_popen):
        mock_popen.return_value = MagicMock()
        tool = OpenApplicationTool()

        for app_name in ["paint", "settings", "task_manager", "terminal", "file_explorer"]:
            res = tool.execute(application=app_name)
            assert res.success is True
            assert res.data["opened"] is True
            assert res.data["application"] == app_name
            # Check shell=False
            call_kwargs = mock_popen.call_args[1]
            assert call_kwargs.get("shell") is False

    @patch("app.tools.open_application.subprocess.Popen")
    @patch("app.tools.open_application.platform.system", return_value="Windows")
    def test_launch_failure_when_executable_not_found(self, mock_sys, mock_popen):
        mock_popen.side_effect = FileNotFoundError("Executable not found")
        tool = OpenApplicationTool()
        res = tool.execute(application="paint")
        assert res.success is False
        assert "not found" in res.error.lower() or "could not open" in res.error.lower()

    # ------------------------------------------------------------------
    # 4. AgentCore Integration & Natural Responses
    # ------------------------------------------------------------------
    @pytest.mark.asyncio
    async def test_agent_core_natural_launch_responses(self):
        test_cases = [
            ("paint", "Opening Paint."),
            ("file_explorer", "Opening File Explorer."),
            ("settings", "Opening Settings."),
            ("task_manager", "Opening Task Manager."),
            ("terminal", "Opening Terminal."),
        ]

        for app_arg, expected_reply in test_cases:
            class FakeProvider:
                name = "fake"
                def __init__(self, app_name):
                    self.app_name = app_name
                    self.calls = 0
                async def generate(self, messages, *, model, tools=None):
                    self.calls += 1
                    if self.calls == 1:
                        return GenerateResponse(
                            content="",
                            tool_calls=(ToolCall(name="open_application", args={"application": self.app_name}),),
                            model=model,
                        )
                    return GenerateResponse(content=expected_reply, tool_calls=(), model=model)
                async def aclose(self):
                    pass

            agent, _ = _make_agent(FakeProvider(app_arg))
            with patch("app.tools.open_application.subprocess.Popen", return_value=MagicMock()), \
                 patch("app.tools.open_application.platform.system", return_value="Windows"):
                resp = await agent.handle_chat(ChatRequest(message=f"Open {app_arg}"))
                assert expected_reply in resp.reply
                assert "[Tool result:" not in resp.reply
