"""Tests for safety controls on visual and desktop computer interaction.

Covers:
1. Normal low-risk action executes directly (e.g. mouse_move, ordinary click, scroll, open_application).
2. Confirmation-required action halts and creates pending action via ConfirmationManager
   (e.g., clicking Delete, Send Message, Submit Order, Buy Now, typing destructive command).
3. Rejected confirmation cancels the pending action cleanly without executing.
4. Confirmed action executes after explicit user approval.
5. Vague responses are NEVER interpreted as confirmation.
6. Privacy protection: passwords, tokens, API keys, and payment info are redacted and blocked.
"""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.click_element import ClickElementTool
from app.tools.confirmation import ConfirmationManager
from app.tools.desktop_input import (
    KeyboardPressKeyTool,
    KeyboardTypeTool,
    MouseClickTool,
    MouseMoveTool,
    MouseScrollTool,
)
from app.tools.input_controller import MockInputBackend, set_input_backend
from app.tools.manager import ToolManager
from app.tools.registry import ToolRegistry
from app.tools.safety import evaluate_action_risk, redact_sensitive_data, is_sensitive_vision_query
from app.vision.processor import (
    BoundingBox,
    MockVisionProvider,
    UIElement,
    VisionManager,
    VisionResult,
    get_vision_manager,
    set_vision_provider,
)


@pytest.fixture(autouse=True)
def setup_environment():
    mock_input = MockInputBackend(screen_size=(1920, 1080))
    set_input_backend(mock_input)
    yield mock_input
    set_input_backend(None)
    set_vision_provider(None)


def _build_agent_with_safety(fake_provider, confirmation_mgr=None):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    for cls in [
        ClickElementTool,
        MouseMoveTool,
        MouseClickTool,
        MouseScrollTool,
        KeyboardTypeTool,
        KeyboardPressKeyTool,
    ]:
        reg.register(cls)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    cm = confirmation_mgr or ConfirmationManager(expires_seconds=120)
    agent = AgentCore(
        router,
        settings,
        conv_mgr,
        memory=mem,
        tool_manager=mgr,
        confirmation_manager=cm,
    )
    return agent, cm, conv_mgr, mgr


# --- 1. Safety unit tests ---

def test_evaluate_action_risk_low_risk():
    is_hr, reason, prompt = evaluate_action_risk("click_element", {"target": "Settings icon"})
    assert is_hr is False

    is_hr, reason, prompt = evaluate_action_risk("mouse_move", {"x": 100, "y": 200})
    assert is_hr is False

    is_hr, reason, prompt = evaluate_action_risk("mouse_scroll", {"amount": -3})
    assert is_hr is False

    is_hr, reason, prompt = evaluate_action_risk("keyboard_type", {"text": "hello world"})
    assert is_hr is False


def test_evaluate_action_risk_high_risk():
    # Deleting files
    is_hr, reason, prompt = evaluate_action_risk("click_element", {"target": "Delete file button"})
    assert is_hr is True
    assert "Delete" in prompt

    # Sending messages
    is_hr, reason, prompt = evaluate_action_risk("click_element", {"target": "Send message button"})
    assert is_hr is True
    assert "Send message" in prompt

    # Purchases
    is_hr, reason, prompt = evaluate_action_risk("click_element", {"target": "Buy now"})
    assert is_hr is True

    # Important forms / payments
    is_hr, reason, prompt = evaluate_action_risk("click_element", {"target": "Confirm payment button"})
    assert is_hr is True

    # Security settings
    is_hr, reason, prompt = evaluate_action_risk("click_element", {"target": "Change password"})
    assert is_hr is True

    # Destructive keyboard commands
    is_hr, reason, prompt = evaluate_action_risk("keyboard_type", {"text": "rm -rf /"})
    assert is_hr is True
    assert "destructive" in prompt.lower()


def test_redact_sensitive_data():
    raw_api = "Here is my secret api_key: sk-1234567890abcdef123456 and token=abc123456789012345"
    redacted = redact_sensitive_data(raw_api)
    assert "sk-1234567890abcdef123456" not in redacted
    assert "[REDACTED_SECRET]" in redacted

    raw_cc = "Payment card 4111 2222 3333 4444 entered."
    redacted_cc = redact_sensitive_data(raw_cc)
    assert "4111 2222 3333 4444" not in redacted_cc
    assert "[REDACTED_PAYMENT_CARD]" in redacted_cc

    raw_pwd = "Your password: SecretPassword123!"
    redacted_pwd = redact_sensitive_data(raw_pwd)
    assert "SecretPassword123!" not in redacted_pwd


@pytest.mark.asyncio
async def test_sensitive_query_blocked():
    mock_prov = MagicMock()
    mock_prov.analyze_image = AsyncMock(return_value=VisionResult(success=True, summary="Some screen content"))
    vm = VisionManager(provider=mock_prov)
    
    # Attempting to ask vision to extract passwords
    res = await vm.analyze_image("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", prompt="Extract all passwords from this screen")
    assert res.success is False
    assert "cannot extract or store sensitive credentials" in res.summary
    assert not mock_prov.analyze_image.called


# --- 2. End-to-End Agent Safety Integration Tests ---

@pytest.mark.asyncio
async def test_normal_low_risk_action_executes_without_confirmation(setup_environment):
    """Low-risk visual click ('Settings icon') executes directly."""
    mock_input = setup_environment

    class LowRiskProvider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            if self.calls == 1:
                return GenerateResponse(
                    content="",
                    tool_calls=(
                        ToolCall(name="click_element", args={"target": "Settings icon", "button": "left"}),
                    ),
                    model=model,
                )
            return GenerateResponse(content="Clicked Settings icon.", tool_calls=(), model=model)

        async def aclose(self):
            pass

    fake = LowRiskProvider()
    agent, cm, conv_mgr, _ = _build_agent_with_safety(fake)

    # Set up vision provider locating settings icon
    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({
            "found": True,
            "target": "Settings icon",
            "box": {"x": 100, "y": 100, "width": 50, "height": 50},
            "confidence": 0.95,
        }),
    )))

    req = ChatRequest(message="Hey TITAN, click the Settings icon.", conversation_id="conv_low_risk")
    resp = await agent.handle_chat(req)

    # No pending action should be created
    assert not cm.has_pending("conv_low_risk")
    # Action executed (recorded in mock_input.actions)
    click_actions = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    assert len(click_actions) == 1
    assert "Clicked" in resp.reply or "Settings" in resp.reply


@pytest.mark.asyncio
async def test_high_risk_action_requires_confirmation(setup_environment):
    """High-risk action ('Delete button') requires explicit confirmation and creates pending action."""
    mock_input = setup_environment

    class HighRiskProvider:
        name = "mock_provider"
        def __init__(self):
            self.calls = 0

        async def generate(self, messages, *, model, tools=None):
            self.calls += 1
            return GenerateResponse(
                content="",
                tool_calls=(
                    ToolCall(name="click_element", args={"target": "Delete button", "button": "left"}),
                ),
                model=model,
            )

        async def aclose(self):
            pass

    fake = HighRiskProvider()
    agent, cm, conv_mgr, _ = _build_agent_with_safety(fake)

    req = ChatRequest(message="Hey TITAN, click the Delete button.", conversation_id="conv_delete")
    resp = await agent.handle_chat(req)

    # Action must NOT have executed yet
    click_actions = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    assert len(click_actions) == 0
    # Pending confirmation MUST be active in ConfirmationManager
    assert cm.has_pending("conv_delete")
    # Prompt asks user for explicit confirmation
    assert "Delete button" in resp.reply
    assert "Should I click it?" in resp.reply or "confirmation" in resp.reply.lower()


@pytest.mark.asyncio
async def test_rejected_confirmation_cancels_action(setup_environment):
    """Saying 'no' or 'cancel' cancels the pending action cleanly."""
    mock_input = setup_environment

    class HighRiskProvider:
        name = "mock_provider"
        async def generate(self, messages, *, model, tools=None):
            return GenerateResponse(
                content="",
                tool_calls=(
                    ToolCall(name="click_element", args={"target": "Delete button", "button": "left"}),
                ),
                model=model,
            )
        async def aclose(self):
            pass

    fake = HighRiskProvider()
    agent, cm, conv_mgr, _ = _build_agent_with_safety(fake)

    # 1. Trigger confirmation requirement
    req1 = ChatRequest(message="Click the Delete button.", conversation_id="conv_reject")
    resp1 = await agent.handle_chat(req1)
    assert cm.has_pending("conv_reject")

    # 2. User says 'no'
    req2 = ChatRequest(message="No, cancel that.", conversation_id="conv_reject")
    resp2 = await agent.handle_chat(req2)

    # Pending removed
    assert not cm.has_pending("conv_reject")
    # Mouse was NEVER clicked
    click_actions = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    assert len(click_actions) == 0
    assert "Cancelled." in resp2.reply


@pytest.mark.asyncio
async def test_confirmed_action_executes_only_after_explicit_confirmation(setup_environment):
    """Saying 'yes' or 'go ahead' executes the pending action."""
    mock_input = setup_environment

    class HighRiskProvider:
        name = "mock_provider"
        async def generate(self, messages, *, model, tools=None):
            # When model is called after confirmed execution, it summarizes
            return GenerateResponse(
                content="I have clicked the Delete button.",
                tool_calls=(),
                model=model,
            )
        async def aclose(self):
            pass

    fake = HighRiskProvider()
    agent, cm, conv_mgr, _ = _build_agent_with_safety(fake)

    set_vision_provider(MockVisionProvider(VisionResult(
        success=True,
        summary=json.dumps({
            "found": True,
            "target": "Delete button",
            "box": {"x": 300, "y": 300, "width": 80, "height": 30},
            "confidence": 0.95,
        }),
    )))

    # 1. Request high-risk action
    cm.create("conv_confirm", "click_element", {"target": "Delete button", "button": "left"}, "Click Delete button")
    assert cm.has_pending("conv_confirm")

    # 2. User confirms explicitly: "yes, do it"
    req_confirm = ChatRequest(message="yes, do it", conversation_id="conv_confirm")
    resp_confirm = await agent.handle_chat(req_confirm)

    # Pending action consumed
    assert not cm.has_pending("conv_confirm")
    # Action successfully executed
    click_actions = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    assert len(click_actions) == 1
    assert "Delete" in resp_confirm.reply


@pytest.mark.asyncio
async def test_vague_response_never_interpreted_as_confirmation(setup_environment):
    """A vague response like 'maybe later' or 'what do you mean?' must NOT execute the action."""
    mock_input = setup_environment

    class Provider:
        name = "mock_provider"
        async def generate(self, messages, *, model, tools=None):
            return GenerateResponse(
                content="I am waiting for your explicit confirmation.",
                tool_calls=(),
                model=model,
            )
        async def aclose(self):
            pass

    fake = Provider()
    agent, cm, conv_mgr, _ = _build_agent_with_safety(fake)

    cm.create("conv_vague", "click_element", {"target": "Delete button", "button": "left"}, "Click Delete button")
    assert cm.has_pending("conv_vague")

    # User says something vague
    req_vague = ChatRequest(message="I don't know, maybe?", conversation_id="conv_vague")
    resp_vague = await agent.handle_chat(req_vague)

    # Must NOT have clicked
    click_actions = [a for a in mock_input.actions if a["action"] == "mouse_click"]
    assert len(click_actions) == 0
    # Must NOT have confirmed
    assert cm.get("conv_vague") is not None
