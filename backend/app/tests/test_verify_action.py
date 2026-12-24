import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.desktop_input import MouseClickTool
from app.tools.input_controller import MockInputBackend, set_input_backend
from app.tools.manager import ToolManager
from app.tools.registry import ToolRegistry
from app.tools.verify_action import (
    VerifyActionTool,
    VisualVerificationResult,
    parse_verify_response,
    verify_screen_outcome,
)
from app.vision.processor import VisionResult


def test_parse_verify_response_success():
    raw_json = """
    {
        "verified": true,
        "expected": "Settings window appears",
        "observed": "Windows Settings window with system category is clearly visible",
        "confidence": 0.95,
        "explanation": "Settings window is open in foreground."
    }
    """
    res = parse_verify_response(raw_json, expected_outcome="Settings window appears")
    assert res.verified is True
    assert "Settings" in res.observed
    assert res.confidence == 0.95
    assert res.error is None


def test_parse_verify_response_markdown_fence():
    raw_md = """```json
    {
        "verified": true,
        "expected": "Chrome is open",
        "observed": "Chrome browser window with new tab page",
        "confidence": 0.88,
        "explanation": "Chrome is open."
    }
    ```"""
    res = parse_verify_response(raw_md, expected_outcome="Chrome is open")
    assert res.verified is True
    assert res.confidence == 0.88


def test_parse_verify_response_failed_outcome():
    raw_json = """
    {
        "verified": false,
        "expected": "Calculator opened",
        "observed": "Only desktop background and icons are visible; Calculator is not present",
        "confidence": 0.90,
        "explanation": "Calculator failed to open."
    }
    """
    res = parse_verify_response(raw_json, expected_outcome="Calculator opened")
    assert res.verified is False
    assert "Calculator is not present" in res.observed
    assert "failed" in res.explanation.lower()


def test_parse_verify_response_low_confidence():
    raw_json = """
    {
        "verified": true,
        "expected": "File saved dialog appeared",
        "observed": "Blurry popup in corner",
        "confidence": 0.40,
        "explanation": "Might be the dialog."
    }
    """
    res = parse_verify_response(raw_json, expected_outcome="File saved dialog appeared", min_confidence=0.60)
    assert res.verified is False
    assert "below required threshold" in (res.error or "")


def test_parse_verify_response_empty_or_malformed():
    res_empty = parse_verify_response("", expected_outcome="anything")
    assert res_empty.verified is False
    assert "empty" in (res_empty.error or "").lower()

    res_malformed = parse_verify_response("completely unparseable garbage", expected_outcome="anything")
    assert res_malformed.verified is False


def test_verify_action_tool_validation():
    tool = VerifyActionTool()
    assert tool.validate_args({"expected": "Chrome is open"}) is True
    assert tool.validate_args({"expected": ""}) is False
    assert tool.validate_args({}) is False
    assert tool.validate_args({"expected": "calc", "min_confidence": 0.8}) is True
    assert tool.validate_args({"expected": "calc", "min_confidence": 1.5}) is False


@pytest.mark.asyncio
async def test_verify_screen_outcome_success():
    mock_provider = MagicMock()
    mock_provider.analyze_image = AsyncMock(
        return_value=VisionResult(
            success=True,
            summary='{"verified": true, "expected": "Settings open", "observed": "Settings window visible", "confidence": 0.95, "explanation": "Success"}',
            extracted_text=["Settings"],
            elements=[],
        )
    )

    with patch("app.tools.verify_action.get_vision_provider", return_value=mock_provider):
        res = await verify_screen_outcome(
            expected_outcome="Settings open",
            base64_data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
        )
        assert res.verified is True
        assert res.observed == "Settings window visible"
        assert res.confidence == 0.95


@pytest.mark.asyncio
async def test_verify_screen_outcome_failure_reported_honestly():
    mock_provider = MagicMock()
    mock_provider.analyze_image = AsyncMock(
        return_value=VisionResult(
            success=True,
            summary='{"verified": false, "expected": "Notepad open", "observed": "Desktop wallpaper only, Notepad is not open", "confidence": 0.92, "explanation": "Notepad was not found."}',
            extracted_text=[],
            elements=[],
        )
    )

    with patch("app.tools.verify_action.get_vision_provider", return_value=mock_provider):
        res = await verify_screen_outcome(
            expected_outcome="Notepad open",
            base64_data="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
        )
        assert res.verified is False
        assert "Notepad was not found" in res.explanation
        assert "Desktop wallpaper only" in res.observed


def test_verify_action_tool_execute_verified():
    tool = VerifyActionTool()
    mock_result = VisualVerificationResult(
        verified=True,
        expected="Settings open",
        observed="Settings window is open in foreground",
        confidence=0.92,
        explanation="Settings window is active.",
    )

    with patch("app.tools.verify_action.verify_screen_outcome", new_callable=AsyncMock, return_value=mock_result):
        res = tool.execute(expected="Settings open")
        assert res.success is True
        assert res.data["verified"] is True
        assert res.data["observed"] == "Settings window is open in foreground"


def test_verify_action_tool_execute_unverified():
    tool = VerifyActionTool()
    mock_result = VisualVerificationResult(
        verified=False,
        expected="Settings open",
        observed="Only taskbar visible",
        confidence=0.85,
        explanation="Settings window failed to open.",
    )

    with patch("app.tools.verify_action.verify_screen_outcome", new_callable=AsyncMock, return_value=mock_result):
        res = tool.execute(expected="Settings open")
        assert res.success is False
        assert res.data["verified"] is False
        assert "failed to open" in res.error


def _make_test_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    reg.register(MouseClickTool)
    reg.register(VerifyActionTool)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent


@pytest.mark.asyncio
async def test_agent_core_action_and_verification_success():
    set_input_backend(MockInputBackend())
    try:
        class FakeProvider:
            name = "mock_provider"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(
                            ToolCall(name="mouse_click", args={"button": "left"}),
                            ToolCall(name="verify_action", args={"expected": "Settings window appears"}),
                        ),
                        model=model,
                    )
                return GenerateResponse(
                    content="Settings window opened successfully.",
                    tool_calls=(),
                    model=model,
                )

            async def aclose(self):
                pass

        fake = FakeProvider()
        agent = _make_test_agent(fake)

        mock_verify_res = VisualVerificationResult(
            verified=True,
            expected="Settings window appears",
            observed="Settings window is open in foreground",
            confidence=0.94,
            explanation="Settings window verified.",
        )

        with patch("app.tools.verify_action.verify_screen_outcome", new_callable=AsyncMock, return_value=mock_verify_res):
            req = ChatRequest(message="Click Settings and confirm it opens")
            resp = await agent.handle_chat(req)
            assert resp.reply is not None
            assert "Settings" in resp.reply
    finally:
        set_input_backend(None)


@pytest.mark.asyncio
async def test_agent_core_action_and_verification_failure_honesty():
    set_input_backend(MockInputBackend())
    try:
        class FakeProvider:
            name = "mock_provider"
            def __init__(self):
                self.calls = 0

            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(
                            ToolCall(name="mouse_click", args={"button": "left"}),
                            ToolCall(name="verify_action", args={"expected": "Settings window appears"}),
                        ),
                        model=model,
                    )
                # Second turn: Model receives the tool results (verify_action returned failure)
                return GenerateResponse(
                    content="I clicked, but the Settings window did not open.",
                    tool_calls=(),
                    model=model,
                )

            async def aclose(self):
                pass

        fake = FakeProvider()
        agent = _make_test_agent(fake)

        mock_verify_res = VisualVerificationResult(
            verified=False,
            expected="Settings window appears",
            observed="Desktop wallpaper, no window opened",
            confidence=0.91,
            explanation="Settings window did not open.",
        )

        with patch("app.tools.verify_action.verify_screen_outcome", new_callable=AsyncMock, return_value=mock_verify_res):
            req = ChatRequest(message="Click Settings and verify it opens")
            resp = await agent.handle_chat(req)
            assert resp.reply is not None
            # Must honestly report that it failed or could not verify
            assert "did not open" in resp.reply or "couldn't verify" in resp.reply.lower() or "failed" in resp.reply.lower()
    finally:
        set_input_backend(None)
