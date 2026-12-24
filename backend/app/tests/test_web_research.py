"""Focused tests for Autonomous Web Research Foundation."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import httpx

from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager
from app.tools.search_web import SearchWebTool
from app.tools.fetch_web_page import FetchWebPageTool, _is_safe_url, _clean_html_to_text


def _make_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    reg.register(SearchWebTool)
    reg.register(FetchWebPageTool)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr


# ==============================================================================
# 1. Web Page Safety & HTML Cleaning Tests
# ==============================================================================

class TestFetchWebPageSafety:
    def test_safe_http_https_urls(self):
        is_safe, err = _is_safe_url("https://en.wikipedia.org/wiki/Artificial_intelligence")
        assert is_safe is True
        assert err is None

        is_safe, err = _is_safe_url("http://example.com/research")
        assert is_safe is True

    def test_unsafe_schemes_blocked(self):
        # File, javascript, data, ftp schemes blocked
        for unsafe in ["file:///etc/passwd", "file://C:/Windows/notepad.exe", "javascript:alert(1)", "ftp://ftp.example.com"]:
            is_safe, err = _is_safe_url(unsafe)
            assert is_safe is False
            assert "Unsupported URL scheme" in err or "Restricted" in err

    def test_private_and_localhost_ips_blocked(self):
        for local in ["http://localhost:8000/secret", "http://127.0.0.1:5000", "http://192.168.1.1/admin", "http://10.0.0.1"]:
            is_safe, err = _is_safe_url(local)
            assert is_safe is False
            assert "restricted" in err.lower()

    def test_html_cleaning_strips_tags_and_scripts(self):
        raw_html = """
        <html>
          <head><title>Research Article</title><script>var secret = 123;</script></head>
          <body>
            <h1>Quantum Computing Milestone</h1>
            <p>Scientists achieved a new record in <b>quantum coherence</b>.</p>
            <style>.banner { color: red; }</style>
            <div>The experiment demonstrated 99.9% gate fidelity.</div>
          </body>
        </html>
        """
        cleaned = _clean_html_to_text(raw_html)
        assert "var secret" not in cleaned
        assert ".banner" not in cleaned
        assert "Quantum Computing Milestone" in cleaned
        assert "quantum coherence" in cleaned
        assert "99.9% gate fidelity" in cleaned


# ==============================================================================
# 2. FetchWebPageTool Execution Tests
# ==============================================================================

class TestFetchWebPageTool:
    def test_successful_page_fetch(self):
        tool = FetchWebPageTool()
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.url = "https://example.com/article"
        mock_response.headers = {"content-type": "text/html"}
        mock_response.text = "<html><body><h1>AI Breakthrough</h1><p>Detailed findings...</p></body></html>"

        with patch("httpx.Client.get", return_value=mock_response):
            res = tool.execute(url="https://example.com/article")
            assert res.success is True
            assert "AI Breakthrough" in res.data["text"]

    def test_binary_download_rejected(self):
        tool = FetchWebPageTool()
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/pdf"}
        mock_response.text = "%PDF-1.4..."

        with patch("httpx.Client.get", return_value=mock_response):
            res = tool.execute(url="https://example.com/file.pdf")
            assert res.success is False
            assert "Binary file downloads are not permitted" in res.error

    def test_timeout_handling(self):
        tool = FetchWebPageTool()
        with patch("httpx.Client.get", side_effect=httpx.TimeoutException("Connection timed out")):
            res = tool.execute(url="https://slow-site.com")
            assert res.success is False
            assert "Timed out" in res.error

    def test_http_error_handling(self):
        tool = FetchWebPageTool()
        mock_response = MagicMock(spec=httpx.Response)
        mock_response.status_code = 404
        with patch("httpx.Client.get", return_value=mock_response):
            res = tool.execute(url="https://example.com/missing")
            assert res.success is False
            assert "HTTP 404" in res.error


# ==============================================================================
# 3. Autonomous Multi-Step Research & Loop Prevention in AgentCore
# ==============================================================================

class TestAutonomousWebResearch:
    @pytest.mark.asyncio
    async def test_multi_step_research_flow(self):
        # Turn 1: LLM searches for query
        # Turn 2: LLM fetches the relevant article
        # Turn 3: LLM synthesizes final answer
        calls = 0

        class FakeMultiStepResearchProvider:
            name = "fake"
            async def generate(self, messages, *, model, tools=None):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="search_web", args={"query": "Voyager 1 status 2026"}),),
                        model=model,
                    )
                elif calls == 2:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="fetch_web_page", args={"url": "https://nasa.gov/voyager-update"}),),
                        model=model,
                    )
                return GenerateResponse(
                    content="Voyager 1 is currently operating in interstellar space over 15 billion miles from Earth, continuing to transmit scientific data.",
                    tool_calls=(),
                    model=model,
                )
            async def aclose(self):
                pass

        mock_page_response = MagicMock(spec=httpx.Response)
        mock_page_response.status_code = 200
        mock_page_response.url = "https://nasa.gov/voyager-update"
        mock_page_response.headers = {"content-type": "text/html"}
        mock_page_response.text = "<html><body><h1>Voyager Update</h1><p>Voyager 1 continues its journey in interstellar space.</p></body></html>"

        agent, _ = _make_agent(FakeMultiStepResearchProvider())
        with patch("app.tools.search_web.webbrowser.open", return_value=True), \
             patch("httpx.Client.get", return_value=mock_page_response):
            resp = await agent.handle_chat(ChatRequest(message="What is the latest status of Voyager 1?"))
            assert "Voyager 1" in resp.reply
            assert "interstellar space" in resp.reply
            assert "[Tool result:" not in resp.reply
            assert calls == 3

    @pytest.mark.asyncio
    async def test_url_deduplication_and_loop_prevention(self):
        # Provider keeps requesting the same URL — loop protection must prevent infinite loop
        calls = 0

        class FakeInfiniteLoopProvider:
            name = "fake"
            async def generate(self, messages, *, model, tools=None):
                nonlocal calls
                calls += 1
                return GenerateResponse(
                    content="",
                    tool_calls=(ToolCall(name="fetch_web_page", args={"url": "https://example.com/same-page"}),),
                    model=model,
                )
            async def aclose(self):
                pass

        mock_resp = MagicMock(spec=httpx.Response)
        mock_resp.status_code = 200
        mock_resp.url = "https://example.com/same-page"
        mock_resp.headers = {"content-type": "text/html"}
        mock_resp.text = "<p>Sample content</p>"

        agent, _ = _make_agent(FakeInfiniteLoopProvider())
        with patch("httpx.Client.get", return_value=mock_resp):
            resp = await agent.handle_chat(ChatRequest(message="Keep reading same page."))
            # Should break cleanly via seen signatures / duplicate protection without hanging
            assert resp.reply is not None
            assert "[Tool result:" not in resp.reply
            assert calls <= 3
