"""Tests for OpenRouter free daily quota exhaustion, tool result leak prevention,
natural fallback generation, and Windows application launching reliability.
"""

import asyncio
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
import httpx

from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.main import create_app
from app.agent.core import AgentCore, _format_natural_tool_response, _sanitize_response, _cleanup_intermediate_tool_messages
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.memory.manager import MemoryManager
from app.models.schemas import ChatMessage, ChatRequest
from app.providers.base import GenerateResponse, ProviderError, ToolCall
from app.providers.openrouter import OpenRouterProvider, _is_free_model, _is_daily_free_quota_error
from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager
from app.tools.calculator import CalculatorTool
from app.tools.time import TimeTool
from app.tools.open_url import OpenUrlTool
from app.tools.search_web import SearchWebTool
from app.tools.open_application import OpenApplicationTool, _resolve_windows_command


def _make_openrouter(fallback_models=None, max_attempts=3):
    return OpenRouterProvider(
        api_key="sk-test-key-must-never-leak",
        base_url="https://openrouter.ai/api/v1",
        timeout=35,
        fallback_models=fallback_models or [],
        max_attempts=max_attempts,
    )


def _mock_response(status_code: int, json_body: dict):
    mock = MagicMock(spec=httpx.Response)
    mock.status_code = status_code
    mock.text = json.dumps(json_body)
    mock.json.return_value = json_body
    return mock


def _make_agent(fake_provider, tools=None):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    if tools is None:
        for cls in [CalculatorTool, TimeTool, OpenUrlTool, SearchWebTool, OpenApplicationTool]:
            reg.register(cls)
    else:
        for cls in tools:
            reg.register(cls)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr, mem


# ==============================================================================
# 1. OpenRouter Daily Free Quota Exhaustion Tests
# ==============================================================================

class TestOpenRouterFreeQuotaExhaustion:
    def test_free_model_detection(self):
        assert _is_free_model("openrouter/free") is True
        assert _is_free_model("liquid/lfm-2.5-2.6b:free") is True
        assert _is_free_model("google/gemma-4-26b-a4b-it:free") is True
        assert _is_free_model("openai/gpt-4o-mini") is False
        assert _is_free_model("anthropic/claude-3-haiku") is False

    def test_daily_free_quota_error_detection(self):
        assert _is_daily_free_quota_error(429, '{"error": {"message": "Rate limit exceeded: free-models-per-day"}}') is True
        assert _is_daily_free_quota_error(429, "openrouter_free_tier_daily limit exceeded") is True
        assert _is_daily_free_quota_error(429, "free-models-per-day limit reached") is True
        assert _is_daily_free_quota_error(429, "rate limit exceeded: free-model daily quota") is True
        # Check header remaining 0
        headers_zero = httpx.Headers({"x-ratelimit-remaining": "0", "x-ratelimit-limit-type": "free_tier_daily"})
        assert _is_daily_free_quota_error(429, "quota reached", headers_zero) is True
        # Transient 429 without free-models-per-day
        assert _is_daily_free_quota_error(429, '{"error": {"message": "Too many requests, slow down"}}') is False
        assert _is_daily_free_quota_error(500, "free-models-per-day") is False

    @pytest.mark.asyncio
    async def test_quota_exhaustion_raises_clean_429_provider_error(self):
        provider = _make_openrouter(fallback_models=["liquid/lfm-2.5-2.6b:free", "google/gemma-4-26b-a4b-it:free"])
        resp_429 = _mock_response(429, {"error": {"message": "Rate limit exceeded: free-models-per-day", "code": 429}})
        provider._client.post = AsyncMock(return_value=resp_429)

        with pytest.raises(ProviderError) as exc_info:
            await provider.generate([ChatMessage(role="user", content="Hello")], model="openrouter/free")

        err = exc_info.value
        assert err.status_code == 429
        assert "free-model limit has been reached" in str(err).lower() or "limit resets" in str(err).lower()
        # Ensure API key is never in error string
        assert "sk-test-key-must-never-leak" not in str(err)
        # Crucial: verify that NO subsequent requests were wasted on other free models
        assert provider._client.post.call_count == 1

    @pytest.mark.asyncio
    async def test_quota_exhaustion_openrouter_free_tier_daily(self):
        provider = _make_openrouter(fallback_models=["google/gemma-4-26b-a4b-it:free"])
        resp_429 = _mock_response(429, {"error": {"message": "openrouter_free_tier_daily limit exceeded", "code": 429}})
        provider._client.post = AsyncMock(return_value=resp_429)

        with pytest.raises(ProviderError) as exc_info:
            await provider.generate([ChatMessage(role="user", content="Hello")], model="openrouter/free")

        err = exc_info.value
        assert err.status_code == 429
        assert provider._client.post.call_count == 1

    @pytest.mark.asyncio
    async def test_quota_exhaustion_skips_free_models_and_tries_paid_model(self):
        provider = _make_openrouter(fallback_models=["liquid/lfm-2.5-2.6b:free", "openai/gpt-4o-mini"])
        resp_429 = _mock_response(429, {"error": {"message": "Rate limit exceeded: free-models-per-day", "code": 429}})
        resp_200 = _mock_response(200, {"choices": [{"message": {"content": "Hello from paid model", "tool_calls": []}}]})
        provider._client.post = AsyncMock(side_effect=[resp_429, resp_200])

        res = await provider.generate([ChatMessage(role="user", content="Hello")], model="openrouter/free")
        assert res.content == "Hello from paid model"
        assert res.model == "openai/gpt-4o-mini"
        # Total calls = 2 (first free model 429, second free model skipped, paid model called)
        assert provider._client.post.call_count == 2
        second_call_model = provider._client.post.call_args_list[1][1]["json"]["model"]
        assert second_call_model == "openai/gpt-4o-mini"

    @pytest.mark.asyncio
    async def test_transient_rate_limit_preserves_normal_fallback(self):
        provider = _make_openrouter(fallback_models=["fallback/a:free"])
        resp_transient_429 = _mock_response(429, {"error": {"message": "Rate limit exceeded, try again in 1s", "code": 429}})
        resp_200 = _mock_response(200, {"choices": [{"message": {"content": "Fallback success", "tool_calls": []}}]})
        provider._client.post = AsyncMock(side_effect=[resp_transient_429, resp_200])

        res = await provider.generate([ChatMessage(role="user", content="Hello")], model="openrouter/free")
        assert res.content == "Fallback success"
        assert res.model == "fallback/a:free"
        assert provider._client.post.call_count == 2

    def test_chat_route_preserves_429_status_code(self):
        app = create_app()
        with TestClient(app) as client:
            with patch.object(
                app.state.agent,
                "handle_chat",
                side_effect=ProviderError("I'm temporarily unable to reach my AI service because the current request limit has been reached. Please try again later.", status_code=429),
            ):
                resp = client.post("/api/v1/chat", json={"message": "Hello"})
                assert resp.status_code == 429
                assert "current request limit has been reached" in resp.json()["detail"].lower()
                assert resp.status_code != 502


# ==============================================================================
# 2. Tool Result Leak Prevention & Natural Fallback Responses
# ==============================================================================

class TestToolResultLeakPrevention:
    @pytest.mark.asyncio
    async def test_sanitizer_removes_raw_tool_results_and_json(self):
        tools = [{"tool": "open_url", "success": True, "data": {"url": "https://www.youtube.com", "opened": True}}]
        raw_leak = "[Tool result: open_url succeeded] -> {'url': 'https://www.youtube.com', 'opened': True}"
        cleaned = _sanitize_response(raw_leak, tools)
        assert cleaned == "Opening YouTube."
        assert "[Tool result:" not in cleaned
        assert "{'url'" not in cleaned

    @pytest.mark.asyncio
    async def test_sanitizer_replaces_raw_json_dict_reply(self):
        tools = [{"tool": "open_application", "success": True, "data": {"application": "notepad", "opened": True}}]
        raw_dict = "{'application': 'notepad', 'command': 'notepad.exe', 'opened': True}"
        cleaned = _sanitize_response(raw_dict, tools)
        assert cleaned == "Notepad is open."

    @pytest.mark.asyncio
    async def test_open_url_success_with_failed_second_llm_returns_natural_fallback(self):
        class FakeProviderFailSecond:
            name = "fake"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="open_url", args={"url": "YouTube"}),),
                        model=model,
                    )
                # Second call fails (e.g. rate limit / timeout / network error)
                raise ProviderError("OpenRouter 429 rate limit", status_code=429)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProviderFailSecond(), tools=[OpenUrlTool])
        with patch("app.tools.open_url.webbrowser.open", return_value=True):
            resp = await agent.handle_chat(ChatRequest(message="Open YouTube."))
            # Should NOT crash with 502 or 429; should return safe natural fallback
            assert resp.reply == "Opening YouTube."
            assert "[Tool result:" not in resp.reply

    @pytest.mark.asyncio
    async def test_open_application_notepad_with_failed_second_llm(self):
        class FakeProviderFailSecond:
            name = "fake"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="open_application", args={"application": "Notepad"}),),
                        model=model,
                    )
                raise ProviderError("Second pass failure", status_code=500)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProviderFailSecond(), tools=[OpenApplicationTool])
        with patch("app.tools.open_application.subprocess.Popen", return_value=MagicMock()), \
             patch("app.tools.open_application.platform.system", return_value="Windows"):
            resp = await agent.handle_chat(ChatRequest(message="Open Notepad."))
            assert resp.reply == "Notepad is open."

    @pytest.mark.asyncio
    async def test_calculator_with_failed_second_llm(self):
        class FakeProviderFailSecond:
            name = "fake"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="calculator", args={"expression": "25 * 37"}),),
                        model=model,
                    )
                raise ProviderError("Second pass failure", status_code=504)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProviderFailSecond(), tools=[CalculatorTool])
        resp = await agent.handle_chat(ChatRequest(message="Calculate 25 * 37."))
        assert resp.reply == "The answer is 925."

    @pytest.mark.asyncio
    async def test_search_web_with_failed_second_llm(self):
        class FakeProviderFailSecond:
            name = "fake"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="search_web", args={"query": "Python tutorials"}),),
                        model=model,
                    )
                raise ProviderError("Second pass failure", status_code=502)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProviderFailSecond(), tools=[SearchWebTool])
        with patch("app.tools.search_web.webbrowser.open", return_value=True):
            resp = await agent.handle_chat(ChatRequest(message="Search for Python tutorials."))
            assert "Python tutorials" in resp.reply
            assert "[Tool result:" not in resp.reply

    @pytest.mark.asyncio
    async def test_failed_tool_does_not_claim_success(self):
        class FakeProviderFailSecond:
            name = "fake"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="open_application", args={"application": "Calculator"}),),
                        model=model,
                    )
                raise ProviderError("Second pass error", status_code=502)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProviderFailSecond(), tools=[OpenApplicationTool])
        with patch("app.tools.open_application.subprocess.Popen", side_effect=FileNotFoundError("not found")), \
             patch("app.tools.open_application.platform.system", return_value="Linux"), \
             patch("app.tools.open_application.shutil.which", return_value=None):
            resp = await agent.handle_chat(ChatRequest(message="Open Calculator."))
            assert "couldn't open" in resp.reply.lower() or "could not" in resp.reply.lower()
            assert "opening calculator" not in resp.reply.lower()

    @pytest.mark.asyncio
    async def test_multi_tool_partial_success_fallback(self):
        class FakeProviderMultiFail:
            name = "fake"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(
                            ToolCall(name="open_url", args={"url": "YouTube"}),
                            ToolCall(name="open_application", args={"application": "Calculator"}),
                        ),
                        model=model,
                    )
                raise ProviderError("Second pass error", status_code=502)

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProviderMultiFail(), tools=[OpenUrlTool, OpenApplicationTool])
        with patch("app.tools.open_url.webbrowser.open", return_value=True), \
             patch("app.tools.open_application.subprocess.Popen", side_effect=FileNotFoundError("not found")), \
             patch("app.tools.open_application.platform.system", return_value="Linux"), \
             patch("app.tools.open_application.shutil.which", return_value=None):
            resp = await agent.handle_chat(ChatRequest(message="Open YouTube and Calculator."))
            assert "Opening YouTube" in resp.reply
            assert "couldn't open Calculator" in resp.reply or "could not" in resp.reply.lower()

    @pytest.mark.asyncio
    async def test_no_intermediate_tool_markers_in_stored_messages(self):
        class FakeProviderNormal:
            name = "fake"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="open_url", args={"url": "YouTube"}),),
                        model=model,
                    )
                return GenerateResponse(content="Opening YouTube.", tool_calls=(), model=model)

            async def aclose(self):
                pass

        agent, conv_mgr, _ = _make_agent(FakeProviderNormal(), tools=[OpenUrlTool])
        with patch("app.tools.open_url.webbrowser.open", return_value=True):
            resp = await agent.handle_chat(ChatRequest(message="Open YouTube.", conversation_id="conv-clean-test"))
            conv = conv_mgr.get_or_create("conv-clean-test")
            # Verify no messages in conv.messages contain [Tool result: or [System note:
            for m in conv.messages:
                assert not m.content.startswith("[Tool result:")
                assert not m.content.startswith("[System note:")
            # Only user message and clean assistant message
            assert len(conv.messages) == 2
            assert conv.messages[0].role == "user"
            assert conv.messages[1].role == "assistant"
            assert conv.messages[1].content == "Opening YouTube."


    @pytest.mark.asyncio
    async def test_markdown_and_code_blocks_preserved(self):
        code_markdown = """Here is a Python function:
```python
def hello_world():
    return {"status": "ok", "message": "hello"}
```
This is **bold** and *italic* markdown."""
        sanitized = _sanitize_response(code_markdown, [])
        assert "def hello_world():" in sanitized
        assert '{"status": "ok", "message": "hello"}' in sanitized
        assert "```python" in sanitized
        assert "**bold**" in sanitized


# ==============================================================================
# 3. Windows Application Launch Reliability Tests
# ==============================================================================

class TestWindowsApplicationReliability:
    def test_windows_command_resolution_calculator(self):
        cmds = _resolve_windows_command("calculator")
        assert len(cmds) > 0
        assert any("calc" in c.lower() for c in cmds)

    def test_windows_command_resolution_notepad(self):
        cmds = _resolve_windows_command("notepad")
        assert len(cmds) > 0
        assert any("notepad" in c.lower() for c in cmds)

    def test_windows_strict_allowlist_enforced(self):
        tool = OpenApplicationTool()
        assert tool.validate_args({"application": "calculator"}) is True
        assert tool.validate_args({"application": "calc"}) is True
        assert tool.validate_args({"application": "notepad"}) is True
        assert tool.validate_args({"application": "text editor"}) is True
        assert tool.validate_args({"application": "editor"}) is True
        assert tool.validate_args({"application": "file explorer"}) is True
        assert tool.validate_args({"application": "browser"}) is True
        assert tool.validate_args({"application": "paint"}) is True
        assert tool.validate_args({"application": "settings"}) is True
        assert tool.validate_args({"application": "task manager"}) is True
        assert tool.validate_args({"application": "terminal"}) is True
        # Blocked dangerous or unallowed apps
        assert tool.validate_args({"application": "cmd"}) is False
        assert tool.validate_args({"application": "cmd.exe"}) is False
        assert tool.validate_args({"application": "powershell"}) is False
        assert tool.validate_args({"application": "powershell.exe"}) is False
        assert tool.validate_args({"application": "bash"}) is False
        assert tool.validate_args({"application": "regedit"}) is False
        assert tool.validate_args({"application": "rm -rf /"}) is False

    @patch("app.tools.open_application.subprocess.Popen")
    @patch("app.tools.open_application.platform.system", return_value="Windows")
    def test_windows_launch_uses_shell_false(self, mock_system, mock_popen):
        mock_popen.return_value = MagicMock()
        tool = OpenApplicationTool()
        res = tool.execute(application="Notepad")
        assert res.success is True
        assert mock_popen.called
        # Check shell=False was explicitly passed
        call_kwargs = mock_popen.call_args[1]
        assert call_kwargs.get("shell") is False

    @patch("app.tools.open_application.subprocess.Popen")
    @patch("app.tools.open_application.platform.system", return_value="Windows")
    def test_windows_launch_fails_gracefully_when_popen_raises(self, mock_system, mock_popen):
        mock_popen.side_effect = FileNotFoundError("Executable not found")
        tool = OpenApplicationTool()
        res = tool.execute(application="Notepad")
        assert res.success is False
        assert "not found" in res.error.lower() or "could not open" in res.error.lower()


# ==============================================================================
# 4. Regression Tests for Exception Handling and UnboundLocalError
# ==============================================================================

class TestAgentExceptionPathsAndUnboundLocalError:
    @pytest.mark.asyncio
    async def test_provider_quota_failure_before_tools_no_unbound_local_error(self):
        """When provider fails on the first pass (e.g. 429 quota exhaustion), no UnboundLocalError is raised."""
        class FailingProvider:
            name = "openrouter"
            async def generate(self, messages, *, model, tools=None):
                raise ProviderError(
                    "I'm temporarily unable to reach my AI service because the free-model limit has been reached. Please try again after the limit resets.",
                    status_code=429,
                )
            async def aclose(self):
                pass

        agent, conv_mgr, _ = _make_agent(FailingProvider())
        with pytest.raises(ProviderError) as exc_info:
            await agent.handle_chat(ChatRequest(message="Hello", conversation_id="quota-pre-tool"))

        assert exc_info.value.status_code == 429
        assert "free-model limit" in str(exc_info.value).lower()
        conv = conv_mgr.get_or_create("quota-pre-tool")
        # Unanswered user message discarded
        assert len(conv.messages) == 0

    @pytest.mark.asyncio
    async def test_provider_failure_after_tool_execution_preserves_natural_fallback(self):
        """When tool succeeds but provider fails on subsequent pass, natural fallback is returned."""
        class FailAfterToolProvider:
            name = "openrouter"
            def __init__(self):
                self.calls = 0
            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="calculator", args={"expression": "10 + 20"}),),
                        model=model,
                    )
                raise ProviderError("Rate limit exceeded: free-models-per-day", status_code=429)
            async def aclose(self):
                pass

        agent, conv_mgr, _ = _make_agent(FailAfterToolProvider(), tools=[CalculatorTool])
        resp = await agent.handle_chat(ChatRequest(message="Calculate 10 + 20", conversation_id="tool-post-fail"))
        assert resp.reply == "The answer is 30."
        conv = conv_mgr.get_or_create("tool-post-fail")
        assert len(conv.messages) == 2
        assert conv.messages[1].content == "The answer is 30."

    @pytest.mark.asyncio
    async def test_malformed_no_choices_openrouter_response(self):
        """Provider returns 502 with clean ProviderError on empty choices."""
        provider = _make_openrouter()
        empty_choices_resp = _mock_response(200, {"choices": []})
        provider._client.post = AsyncMock(return_value=empty_choices_resp)

        with pytest.raises(ProviderError) as exc_info:
            await provider.generate([ChatMessage(role="user", content="Hello")], model="openrouter/free")

        assert exc_info.value.status_code == 502
        assert "no choices" in str(exc_info.value).lower()

    def test_http_chat_endpoint_remains_controlled_on_quota_error(self):
        """The HTTP /api/v1/chat endpoint returns 429 (not 500) when quota is exhausted before tool execution."""
        app = create_app()
        with TestClient(app) as client:
            with patch.object(
                app.state.agent._model_router.get_provider(),
                "generate",
                side_effect=ProviderError(
                    "I'm temporarily unable to reach my AI service because the free-model limit has been reached. Please try again after the limit resets.",
                    status_code=429,
                ),
            ):
                resp = client.post("/api/v1/chat", json={"message": "What is the capital of France?"})
                assert resp.status_code == 429
                assert "free-model limit has been reached" in resp.json()["detail"].lower()
                assert resp.status_code != 500
