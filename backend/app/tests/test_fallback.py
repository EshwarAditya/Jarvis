"""Tests for OpenRouter model routing / fallback."""
import json
import logging
import pytest
from unittest.mock import AsyncMock, MagicMock

import httpx

from app.models.schemas import ChatMessage
from app.providers.base import ProviderError
from app.providers.openrouter import OpenRouterProvider
from app.tools.registry import ToolRegistry
from app.tools.calculator import CalculatorTool
from app.tools.time import TimeTool


def _make_provider(fallback_models=None, max_attempts=3, timeout=35):
    return OpenRouterProvider(
        api_key="sk-test-fallback-key-should-not-log",
        base_url="https://openrouter.ai/api/v1",
        timeout=timeout,
        fallback_models=fallback_models or [],
        max_attempts=max_attempts,
    )


def _mock_response(status_code: int, json_body: dict):
    mock = MagicMock(spec=httpx.Response)
    mock.status_code = status_code
    mock.text = json.dumps(json_body)
    mock.json.return_value = json_body
    return mock


def _success_response(content="Hello", model="openrouter/free"):
    return _mock_response(200, {"choices": [{"message": {"content": content, "tool_calls": []}}]})


@pytest.mark.asyncio
async def test_primary_succeeds():
    provider = _make_provider(fallback_models=["fallback/a:free", "fallback/b:free"])
    provider._client.post = AsyncMock(return_value=_success_response("primary ok"))
    resp = await provider.generate([ChatMessage(role="user", content="hello")], model="openrouter/free", tools=None)
    assert resp.content == "primary ok"
    assert resp.model == "openrouter/free"
    assert provider._client.post.call_count == 1
    # payload should contain model openrouter/free
    called_json = provider._client.post.call_args[1]["json"]
    assert called_json["model"] == "openrouter/free"


@pytest.mark.asyncio
async def test_primary_timeout_fallback_succeeds(caplog):
    caplog.set_level(logging.INFO)
    provider = _make_provider(fallback_models=["fallback/a:free", "fallback/b:free"])
    # first call timeout, second succeeds
    provider._client.post = AsyncMock(side_effect=[httpx.ReadTimeout("read"), _success_response("fallback ok", model="fallback/a:free")])
    resp = await provider.generate([ChatMessage(role="user", content="hello")], model="openrouter/free")
    assert resp.content == "fallback ok"
    assert resp.model == "fallback/a:free"
    assert provider._client.post.call_count == 2
    # check second call used fallback model
    second_call_json = provider._client.post.call_args_list[1][1]["json"]
    assert second_call_json["model"] == "fallback/a:free"
    # API key not in logs
    for rec in caplog.records:
        assert "sk-test-fallback-key" not in rec.getMessage()
        assert "Authorization" not in rec.getMessage()


@pytest.mark.asyncio
async def test_primary_404_fallback_succeeds():
    provider = _make_provider(fallback_models=["fallback/a:free"])
    resp_404 = _mock_response(404, {"error": {"message": "No endpoints found for openrouter/free", "code": 404}})
    provider._client.post = AsyncMock(side_effect=[resp_404, _success_response("fallback after 404")])
    resp = await provider.generate([ChatMessage(role="user", content="hello")], model="openrouter/free")
    assert resp.content == "fallback after 404"
    assert resp.model == "fallback/a:free"
    assert provider._client.post.call_count == 2


@pytest.mark.asyncio
async def test_primary_429_fallback_succeeds():
    provider = _make_provider(fallback_models=["fallback/a:free"])
    resp_429 = _mock_response(429, {"error": {"message": "rate limit exceeded", "code": 429}})
    provider._client.post = AsyncMock(side_effect=[resp_429, _success_response("fallback after 429")])
    resp = await provider.generate([ChatMessage(role="user", content="hello")], model="openrouter/free")
    assert resp.content == "fallback after 429"
    assert resp.model == "fallback/a:free"


@pytest.mark.asyncio
async def test_all_models_fail_clean_error():
    provider = _make_provider(fallback_models=["fallback/a:free", "fallback/b:free"], max_attempts=3)
    resp_404 = _mock_response(404, {"error": {"message": "No endpoints found for openrouter/free", "code": 404}})
    resp_429 = _mock_response(429, {"error": {"message": "rate limit", "code": 429}})
    resp_502 = _mock_response(502, {"error": {"message": "provider error", "code": 502}})
    provider._client.post = AsyncMock(side_effect=[resp_404, resp_429, resp_502])
    with pytest.raises(ProviderError) as exc:
        await provider.generate([ChatMessage(role="user", content="hello")], model="openrouter/free")
    # should be clean error, not raw traceback, and contain last model info
    assert "openrouter" in str(exc.value).lower() or "fallback" in str(exc.value).lower()
    assert provider._client.post.call_count == 3


@pytest.mark.asyncio
async def test_max_attempts_respected():
    provider = _make_provider(
        fallback_models=["a:free", "b:free", "c:free", "d:free"], max_attempts=3
    )
    # Even though 4 fallbacks + primary = 5 total, max_attempts 3 should limit to 3
    resp_404 = _mock_response(404, {"error": {"message": "No endpoints found", "code": 404}})
    provider._client.post = AsyncMock(return_value=resp_404)
    with pytest.raises(ProviderError):
        await provider.generate([ChatMessage(role="user", content="hello")], model="openrouter/free")
    assert provider._client.post.call_count == 3
    # Verify attempt models are deduplicated and capped
    models = [call[1]["json"]["model"] for call in provider._client.post.call_args_list]
    assert models == ["openrouter/free", "a:free", "b:free"]


@pytest.mark.asyncio
async def test_tools_preserved_during_fallback():
    provider = _make_provider(fallback_models=["fallback/a:free"])
    reg = ToolRegistry()
    reg.register(CalculatorTool)
    reg.register(TimeTool)
    tools = reg.list_tools()
    # First attempt 404, second succeeds with tool call
    resp_404 = _mock_response(404, {"error": {"message": "No endpoints found", "code": 404}})
    success_with_tool = _mock_response(200, {"choices": [{"message": {"content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression":"2+2"}'}}]}}]})
    provider._client.post = AsyncMock(side_effect=[resp_404, success_with_tool])
    resp = await provider.generate([ChatMessage(role="user", content="calculate 2+2")], model="openrouter/free", tools=tools)
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "calculator"
    # Verify both attempts had same tools payload
    for call in provider._client.post.call_args_list:
        payload = call[1]["json"]
        assert "tools" in payload
        assert len(payload["tools"]) == 2
        tool_names = {t["function"]["name"] for t in payload["tools"]}
        assert tool_names == {"calculator", "current_time"}
        assert payload["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_successful_model_returned():
    provider = _make_provider(fallback_models=["fallback/a:free", "fallback/b:free"])
    # primary fails 502, fallback succeeds
    resp_502 = _mock_response(502, {"error": {"message": "bad gateway", "code": 502}})
    provider._client.post = AsyncMock(side_effect=[resp_502, _success_response("ok from fallback")])
    resp = await provider.generate([ChatMessage(role="user", content="hi")], model="openrouter/free")
    assert resp.model == "fallback/a:free"


@pytest.mark.asyncio
async def test_api_key_never_in_logs(caplog):
    caplog.set_level(logging.INFO)
    provider = _make_provider(fallback_models=["fallback/a:free"])
    resp_404 = _mock_response(404, {"error": {"message": "No endpoints found for openrouter/free", "code": 404}})
    provider._client.post = AsyncMock(side_effect=[resp_404, _success_response("ok")])
    await provider.generate([ChatMessage(role="user", content="hello")], model="openrouter/free")
    for rec in caplog.records:
        msg = rec.getMessage()
        assert "sk-test-fallback-key-should-not-log" not in msg
        assert "Bearer" not in msg
        assert "Authorization" not in msg


@pytest.mark.asyncio
async def test_no_fallback_list_still_works():
    provider = _make_provider(fallback_models=[], max_attempts=3)
    provider._client.post = AsyncMock(return_value=_success_response("primary only"))
    resp = await provider.generate([ChatMessage(role="user", content="hello")], model="openrouter/free")
    assert resp.content == "primary only"
    assert provider._client.post.call_count == 1


@pytest.mark.asyncio
async def test_duplicate_fallback_deduped():
    provider = _make_provider(fallback_models=["openrouter/free", "fallback/a:free", "fallback/a:free"], max_attempts=3)
    attempt_list = provider._build_attempt_list("openrouter/free")
    assert attempt_list == ["openrouter/free", "fallback/a:free"]
    # Also test that second call doesn't duplicate primary
    provider2 = _make_provider(fallback_models=["a:free", "a:free", "b:free"])
    assert provider2._build_attempt_list("a:free") == ["a:free", "b:free"]
