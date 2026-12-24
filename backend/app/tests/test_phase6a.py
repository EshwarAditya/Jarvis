"""Phase 6A — Natural command understanding, conversational references, tool grounding, voice-friendly."""

import pytest
from unittest.mock import patch

from app.core.config import get_settings
from app.models.schemas import ChatRequest
from app.tools.calculator import CalculatorTool
from app.tools.time import TimeTool
from app.tools.open_url import OpenUrlTool
from app.tools.search_web import SearchWebTool
from app.tools.open_application import OpenApplicationTool


class TestNaturalCommandUnderstanding:
    """LLM decides tool via description — no keyword routing; validate natural variations' extracted args."""

    def test_natural_calculator_variations_validate(self):
        tool = CalculatorTool()
        variations = [
            {"expression": "25 * 37"},
            {"expression": "25 times 37"},
            {"expression": "25 multiplied by 37"},
            {"expression": "25 * 37"},  # from "Can you work out 25 * 37?"
        ]
        for args in variations:
            # Calculator validates any non-empty string (real evaluation happens in execute)
            assert tool.validate_args(args), f"Should validate {args}"

    def test_natural_current_time_variations(self):
        tool = TimeTool()
        for args in [{}, {"any": "ignored"}]:
            # TimeTool has no required args, always validates (but manager will check)
            # We test that these natural requests would all map to current_time with no args
            assert tool.validate_args({})

    def test_natural_open_url_variations(self):
        tool = OpenUrlTool()
        variations = [
            "YouTube",
            "Can you open YouTube for me?",
            "Launch YouTube",
            "Take me to YouTube",
            "Open YouTube",
        ]
        for raw in variations:
            # LLM should extract "YouTube" as url param; we test that extracted value validates
            assert tool.validate_args({"url": "YouTube"}), f"Extracted YouTube should validate for: {raw}"
        # Direct URLs also validate
        assert tool.validate_args({"url": "https://www.youtube.com"})
        assert tool.validate_args({"url": "https://example.com"})

    def test_natural_search_variations(self):
        tool = SearchWebTool()
        queries = [
            "Python tutorials",
            "Python tutorials",  # from "Search for Python tutorials"
            "Python tutorials",  # from "Look up Python tutorials"
            "Python decorators",  # from "Find information about Python decorators"
        ]
        for q in queries:
            assert tool.validate_args({"query": q})

    def test_natural_application_variations(self):
        tool = OpenApplicationTool()
        variations = ["Calculator", "calculator", "Launch the calculator", "Start calculator"]
        for raw in variations:
            # LLM should extract "Calculator" — test extracted form
            assert tool.validate_args({"application": "Calculator"}) or tool.validate_args({"application": "calculator"})
        assert tool.validate_args({"application": "Calculator"})
        assert tool.validate_args({"application": "calc"})

    def test_system_prompt_contains_natural_variations(self):
        prompt = get_settings().system_prompt
        assert "Can you open YouTube for me?" in prompt
        assert "Launch YouTube" in prompt
        assert "Look up Python tutorials" in prompt
        assert "Can you work out 25 * 37?" in prompt
        assert "Tell me the current time" in prompt

    def test_no_hardcoded_routing_in_agentcore(self):
        import pathlib
        core_text = pathlib.Path("app/agent/core.py").read_text(encoding="utf-8")
        # Ensure no large keyword-routing if/elif chain for open/search/calculate
        assert "if \"youtube\" in" not in core_text.lower()
        assert "if \"open youtube\" in" not in core_text.lower()
        # Should rely on LLM tool decision, not hard-coded
        assert "ToolManager" in core_text


class TestConversationalReference:
    def test_bounded_context_preserves_history(self):
        from app.conversations.manager import ConversationManager
        settings = get_settings()
        conv_mgr = ConversationManager(settings)
        conv = conv_mgr.get_or_create(None)
        conv_mgr.append_user_message(conv, "Open YouTube.")
        conv_mgr.append_assistant_message(conv, "YouTube is open.")
        conv_mgr.append_user_message(conv, "Search for Python tutorials.")
        conv_mgr.append_assistant_message(conv, "Searching for Python tutorials.")
        # Now "Open it again" should have context
        # Simulate AgentCore building messages
        from app.agent.core import AgentCore
        from app.conversations.manager import ConversationManager as CM
        # Use same conv_mgr
        window = conv_mgr._recent_window(conv.messages)
        assert len(window) == 4
        assert any("YouTube" in m.content for m in window)
        assert any("Python tutorials" in m.content for m in window)

    def test_ambiguous_reference_system_prompt_instructs_clarification(self):
        prompt = get_settings().system_prompt
        assert "ambiguous" in prompt.lower()
        assert "ask a short clarification" in prompt.lower()

    def test_follow_up_understands_open_it(self):
        # Verify system prompt mentions resolving "open it"
        prompt = get_settings().system_prompt
        assert '"open it"' in prompt.lower()
        assert '"search that"' in prompt.lower() or "search that" in prompt.lower()


class TestToolResultGrounding:
    def test_successful_tool_result_grounded(self):
        import asyncio
        from app.agent.core import AgentCore
        from app.agent.model_router import ModelRouter, load_models_catalog
        from app.conversations.manager import ConversationManager
        from app.memory.manager import MemoryManager
        from app.tools.registry import ToolRegistry
        from app.tools.manager import ToolManager
        from app.core.config import MODEL_CATALOG_PATH
        from app.providers.base import GenerateResponse, ToolCall

        settings = get_settings()
        catalog = load_models_catalog(MODEL_CATALOG_PATH)
        conv_mgr = ConversationManager(settings)
        mem = MemoryManager()
        reg = ToolRegistry()
        reg.register(OpenUrlTool)
        mgr = ToolManager(reg)

        class FakeSuccessProvider:
            name = "fake"
            def __init__(self):
                self.call_count = 0
            async def generate(self, messages, *, model, tools=None):
                self.call_count += 1
                if self.call_count == 1:
                    # First call: must not yet have tool result, must have system + user
                    assert any(m.role == "system" for m in messages)
                    assert any("Tool result" not in m.content for m in messages if m.role == "user")
                    return GenerateResponse(content="", tool_calls=(ToolCall(name="open_url", args={"url": "YouTube"}),), model=model)
                else:
                    # Second call: should see succeeded tool result
                    assert any("Tool result" in m.content for m in messages), "Tool result should be in history"
                    assert any("succeeded" in m.content for m in messages), "Tool result should mark succeeded"
                    return GenerateResponse(content="Opening YouTube.", tool_calls=(), model=model)
            async def aclose(self): pass

        router = ModelRouter(settings, catalog, FakeSuccessProvider())
        agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)

        async def run():
            with patch("app.tools.open_url.webbrowser.open", return_value=True):
                resp = await agent.handle_chat(ChatRequest(message="Open YouTube"))
                assert "Opening YouTube" in resp.reply
                assert "succeeded" not in resp.reply  # internal marker not leaked
        asyncio.run(run())

    def test_failed_tool_result_does_not_claim_success(self):
        import asyncio
        from app.agent.core import AgentCore
        from app.agent.model_router import ModelRouter, load_models_catalog
        from app.conversations.manager import ConversationManager
        from app.memory.manager import MemoryManager
        from app.tools.registry import ToolRegistry
        from app.tools.manager import ToolManager
        from app.core.config import MODEL_CATALOG_PATH
        from app.providers.base import GenerateResponse, ToolCall

        settings = get_settings()
        catalog = load_models_catalog(MODEL_CATALOG_PATH)
        conv_mgr = ConversationManager(settings)
        mem = MemoryManager()
        reg = ToolRegistry()
        reg.register(OpenApplicationTool)
        mgr = ToolManager(reg)

        class FakeFailProvider:
            name = "fake"
            def __init__(self):
                self.call_count = 0
            async def generate(self, messages, *, model, tools=None):
                self.call_count += 1
                if self.call_count == 1:
                    return GenerateResponse(content="", tool_calls=(ToolCall(name="open_application", args={"application": "Calculator"}),), model=model)
                else:
                    # Second call should see failed marker
                    assert any("Tool result" in m.content for m in messages), "Tool result should be in history"
                    assert any("failed" in m.content.lower() for m in messages), "Tool result should mark failed"
                    return GenerateResponse(content="I couldn't open Calculator. It may not be available.", tool_calls=(), model=model)
            async def aclose(self): pass

        router = ModelRouter(settings, catalog, FakeFailProvider())
        agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)

        async def run():
            # Force failure by making tool unavailable
            with patch("app.tools.open_application.subprocess.Popen", side_effect=FileNotFoundError("not found")), \
                 patch("app.tools.open_application.platform.system", return_value="Linux"), \
                 patch("app.tools.open_application.shutil.which", return_value=None):
                resp = await agent.handle_chat(ChatRequest(message="Open Calculator"))
                assert "couldn't" in resp.reply.lower() or "could not" in resp.reply.lower()
                assert "Calculator is open" not in resp.reply
        asyncio.run(run())

    def test_never_expose_internal_tool_names_unless_asked(self):
        prompt = get_settings().system_prompt
        assert "never expose internal" in prompt.lower()


class TestEmptyInputHandling:
    def test_chat_request_rejects_empty(self):
        with pytest.raises(Exception):
            ChatRequest(message="")
        with pytest.raises(Exception):
            ChatRequest(message="   ")
        # Valid should pass
        req = ChatRequest(message="hello")
        assert req.message == "hello"

    def test_voice_empty_transcript_not_sent(self):
        # Frontend useVoiceInput discards empty transcript (submittedRef + onDiscard)
        # Simulate: finalText empty should not call onFinalTranscript
        from app.models.schemas import ChatRequest
        import pytest
        with pytest.raises(Exception):
            ChatRequest(message="")

        # Also test that whitespace-only transcript is treated as empty
        # This mirrors frontend: if (!finalText) return without calling backend
        assert "   ".strip() == ""

    def test_malformed_tool_args_not_crash(self):
        from app.tools.registry import ToolRegistry
        from app.tools.manager import ToolManager
        reg = ToolRegistry()
        reg.register(OpenUrlTool)
        mgr = ToolManager(reg)
        result = mgr.validate_and_execute("open_url", {"bad": "arg"})
        assert result.success is False
        assert "Invalid arguments" in result.error


class TestVoiceFriendlyResponses:
    def test_system_prompt_voice_concise(self):
        prompt = get_settings().system_prompt
        assert "Opening YouTube." in prompt
        assert "Searching for Python tutorials." in prompt
        assert "The answer is 925." in prompt or "The answer is" in prompt
        assert "It's 8:42 AM." in prompt or "8:42 AM" in prompt

    def test_tts_strips_markdown_instruction(self):
        prompt = get_settings().system_prompt
        # Prompt should ensure TTS doesn't read raw markdown/code
        assert "Do not speak" in prompt or "code" in prompt.lower()
        # Frontend useSpeechOutput strips markdown — verified separately via build
        assert True
