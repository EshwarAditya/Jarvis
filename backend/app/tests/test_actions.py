"""Tests for Phase 5C safe action tools."""

import pytest
from unittest.mock import patch

from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager
from app.tools.open_url import OpenUrlTool, SITE_ALLOWLIST
from app.tools.search_web import SearchWebTool
from app.tools.open_application import OpenApplicationTool, APP_ALLOWLIST
from app.tools.calculator import CalculatorTool
from app.tools.time import TimeTool


class TestActionRegistration:
    def test_all_tools_register(self):
        reg = ToolRegistry()
        reg.register(CalculatorTool)
        reg.register(TimeTool)
        reg.register(OpenUrlTool)
        reg.register(SearchWebTool)
        reg.register(OpenApplicationTool)
        tools = reg.list_tools()
        assert "calculator" in tools
        assert "current_time" in tools
        assert "open_url" in tools
        assert "search_web" in tools
        assert "open_application" in tools
        assert len(tools) == 5

    def test_duplicate_action_fails(self):
        reg = ToolRegistry()
        reg.register(OpenUrlTool)
        with pytest.raises(ValueError, match="already registered"):
            reg.register(OpenUrlTool)


class TestOpenUrlTool:
    def test_allowlisted_website(self):
        tool = OpenUrlTool()
        assert tool.validate_args({"url": "YouTube"})
        assert tool.validate_args({"url": "youtube"})
        assert tool.validate_args({"url": "GitHub"})
        assert tool.validate_args({"url": "https://www.youtube.com"})
        assert tool.validate_args({"url": "https://example.com"})

    def test_url_validation(self):
        tool = OpenUrlTool()
        assert tool.validate_args({"url": "https://example.com"})
        assert tool.validate_args({"url": "http://example.com/path?q=1"})
        assert tool.validate_args({"url": "example.com"})
        assert not tool.validate_args({"url": "javascript:alert(1)"})
        assert not tool.validate_args({"url": "file:///etc/passwd"})
        assert not tool.validate_args({"url": ""})
        assert not tool.validate_args({"url": "not a url"})
        assert not tool.validate_args({})

    def test_schema(self):
        tool = OpenUrlTool()
        schema = tool.input_schema
        assert schema["required"] == ["url"]
        assert "url" in schema["properties"]

    @patch("app.tools.open_url.webbrowser.open", return_value=True)
    def test_successful_open_allowlisted(self, mock_open):
        tool = OpenUrlTool()
        result = tool.execute(url="YouTube")
        assert result.success is True
        assert result.tool == "open_url"
        assert result.data["url"] == "https://www.youtube.com"
        mock_open.assert_called_once_with("https://www.youtube.com", new=2)

    @patch("app.tools.open_url.webbrowser.open", return_value=True)
    def test_successful_open_url(self, mock_open):
        tool = OpenUrlTool()
        result = tool.execute(url="https://example.com")
        assert result.success is True
        assert result.data["url"] == "https://example.com"

    def test_blocked_invalid_url(self):
        tool = OpenUrlTool()
        result = tool.execute(url="javascript:alert(1)")
        assert result.success is False
        assert "Invalid or unsupported" in result.error

    def test_permission_is_low(self):
        assert OpenUrlTool().permission == "low"


class TestSearchWebTool:
    def test_schema_validation(self):
        tool = SearchWebTool()
        assert tool.validate_args({"query": "Python tutorials"})
        assert not tool.validate_args({"query": ""})
        assert not tool.validate_args({"query": "   "})
        assert not tool.validate_args({})
        assert not tool.validate_args({"query": "a" * 501})

    @patch("app.tools.search_web.webbrowser.open", return_value=True)
    def test_successful_search(self, mock_open):
        tool = SearchWebTool()
        result = tool.execute(query="Python tutorials")
        assert result.success is True
        assert result.data["query"] == "Python tutorials"
        assert "https://www.google.com/search?q=Python+tutorials" == result.data["url"]
        mock_open.assert_called_once()

    def test_failed_empty_query(self):
        tool = SearchWebTool()
        result = tool.execute(query="")
        assert result.success is False

    def test_permission_is_low(self):
        assert SearchWebTool().permission == "low"


class TestOpenApplicationTool:
    def test_allowlist(self):
        tool = OpenApplicationTool()
        assert tool.validate_args({"application": "Calculator"})
        assert tool.validate_args({"application": "calculator"})
        assert tool.validate_args({"application": "calc"})
        assert tool.validate_args({"application": "Notepad"})
        assert tool.validate_args({"application": "notepad"})

    def test_blocked_dangerous(self):
        tool = OpenApplicationTool()
        assert not tool.validate_args({"application": "cmd"})
        assert not tool.validate_args({"application": "powershell"})
        assert not tool.validate_args({"application": "cmd.exe"})
        assert not tool.validate_args({"application": "bash"})
        assert not tool.validate_args({"application": "rm -rf /"})
        assert not tool.validate_args({"application": ""})
        assert not tool.validate_args({})

    def test_schema_enum(self):
        schema = OpenApplicationTool().input_schema
        assert "application" in schema["properties"]
        assert "enum" in schema["properties"]["application"]

    def test_blocked_execution(self):
        tool = OpenApplicationTool()
        result = tool.execute(application="cmd")
        assert result.success is False
        assert "allowlist" in result.error.lower() or "not in the allowlist" in result.error

    def test_unsupported_application_result(self):
        tool = OpenApplicationTool()
        result = tool.execute(application="Photoshop")
        assert result.success is False

    @patch("app.tools.open_application.subprocess.Popen")
    @patch("app.tools.open_application.platform.system", return_value="Windows")
    def test_successful_open_calculator(self, mock_system, mock_popen):
        mock_popen.return_value = None
        tool = OpenApplicationTool()
        result = tool.execute(application="Calculator")
        assert result.success is True
        assert result.data["application"] == "calculator"
        mock_popen.assert_called()

    def test_permission_is_low(self):
        assert OpenApplicationTool().permission == "low"


class TestToolManagerIntegration:
    def test_open_url_through_manager(self):
        reg = ToolRegistry()
        reg.register(OpenUrlTool)
        mgr = ToolManager(reg)
        with patch("app.tools.open_url.webbrowser.open", return_value=True):
            result = mgr.validate_and_execute("open_url", {"url": "YouTube"})
            assert result.success is True
            assert result.data["url"] == "https://www.youtube.com"

    def test_search_web_through_manager(self):
        reg = ToolRegistry()
        reg.register(SearchWebTool)
        mgr = ToolManager(reg)
        with patch("app.tools.search_web.webbrowser.open", return_value=True):
            result = mgr.validate_and_execute("search_web", {"query": "Python tutorials"})
            assert result.success is True

    def test_open_application_through_manager(self):
        reg = ToolRegistry()
        reg.register(OpenApplicationTool)
        mgr = ToolManager(reg)
        with patch("app.tools.open_application.subprocess.Popen") as mock_popen, \
             patch("app.tools.open_application.platform.system", return_value="Windows"):
            mock_popen.return_value = None
            result = mgr.validate_and_execute("open_application", {"application": "Calculator"})
            assert result.success is True

    def test_unknown_action(self):
        reg = ToolRegistry()
        mgr = ToolManager(reg)
        result = mgr.validate_and_execute("delete_files", {"path": "/"})
        assert result.success is False
        assert "Unknown tool" in result.error

    def test_blocked_dangerous_through_manager(self):
        reg = ToolRegistry()
        reg.register(OpenApplicationTool)
        mgr = ToolManager(reg)
        result = mgr.validate_and_execute("open_application", {"application": "powershell"})
        assert result.success is False
        assert "Invalid arguments" in result.error or "allowlist" in result.error.lower()

    def test_malformed_args(self):
        reg = ToolRegistry()
        reg.register(SearchWebTool)
        mgr = ToolManager(reg)
        result = mgr.validate_and_execute("search_web", {"bad": "arg"})
        assert result.success is False

    def test_unsupported_action_not_registered(self):
        reg = ToolRegistry()
        reg.register(OpenUrlTool)
        mgr = ToolManager(reg)
        result = mgr.validate_and_execute("send_email", {"to": "a@b.com"})
        assert result.success is False


class TestAgentCoreActionIntegration:
    """Test that actions work through AgentCore's two-stage flow (mocked provider)."""

    def test_agent_core_executes_open_url(self):
        import asyncio
        from app.agent.core import AgentCore
        from app.agent.model_router import ModelRouter, load_models_catalog
        from app.conversations.manager import ConversationManager
        from app.memory.manager import MemoryManager
        from app.core.config import get_settings, MODEL_CATALOG_PATH
        from app.models.schemas import ChatRequest
        from app.providers.base import GenerateResponse, ToolCall

        settings = get_settings()
        catalog = load_models_catalog(MODEL_CATALOG_PATH)
        conv_mgr = ConversationManager(settings)
        mem = MemoryManager()
        reg = ToolRegistry()
        reg.register(OpenUrlTool)
        mgr = ToolManager(reg)

        # Fake provider that returns tool call for open_url
        class FakeProvider:
            name = "fake"
            async def generate(self, messages, *, model, tools=None):
                # Check that tools payload includes open_url
                assert tools is not None
                tool_names = set()
                for v in tools.values():
                    inst = v()
                    tool_names.add(inst.name)
                assert "open_url" in tool_names
                # First call: return tool call
                # We need to distinguish first vs second call by checking if tool result already in messages
                # Use robust check for new format "[Tool result: open_url succeeded]" or old "[Tool result: open_url]"
                has_tool_result = any("Tool result" in m.content and "open_url" in m.content for m in messages)
                if not has_tool_result:
                    return GenerateResponse(content="", tool_calls=(ToolCall(name="open_url", args={"url": "YouTube"}),), model=model)
                else:
                    return GenerateResponse(content="Opening YouTube.", tool_calls=(), model=model)
            async def aclose(self): pass

        router = ModelRouter(settings, catalog, FakeProvider())
        agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)

        async def run():
            with patch("app.tools.open_url.webbrowser.open", return_value=True):
                resp = await agent.handle_chat(ChatRequest(message="Open YouTube"))
                assert "Opening YouTube" in resp.reply or "YouTube" in resp.reply
                assert resp.model == settings.openrouter_model or resp.model  # successful model tracked
                return resp

        resp = asyncio.run(run())
        assert resp is not None
