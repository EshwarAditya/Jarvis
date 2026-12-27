"""Tests for Vision processor, AnalyzeScreenTool, and Vision REST API."""

import base64
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from app.main import create_app
from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.conversations.manager import ConversationManager
from app.core.config import get_settings, MODEL_CATALOG_PATH
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager
from app.tools.analyze_screen import AnalyzeScreenTool
from app.vision.processor import (
    BoundingBox,
    MockVisionProvider,
    UIElement,
    VisionResult,
    get_vision_provider,
    set_vision_provider,
    validate_base64_image,
    MAX_IMAGE_BYTES,
)
from app.vision.openrouter import OpenRouterVisionProvider


# Sample 1x1 transparent PNG encoded in base64
SAMPLE_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
SAMPLE_DATA_URI = f"data:image/png;base64,{SAMPLE_PNG_B64}"


@pytest.fixture(autouse=True)
def clean_vision_provider():
    set_vision_provider(None)
    yield
    set_vision_provider(None)


def _make_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    reg.register(AnalyzeScreenTool)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr, mem


# ==============================================================================
# 1. Vision Processor & Validation Tests
# ==============================================================================

class TestVisionValidation:
    def test_valid_base64_raw(self):
        is_valid, cleaned, err = validate_base64_image(SAMPLE_PNG_B64)
        assert is_valid is True
        assert cleaned == SAMPLE_PNG_B64
        assert err is None

    def test_valid_data_uri(self):
        is_valid, cleaned, err = validate_base64_image(SAMPLE_DATA_URI)
        assert is_valid is True
        assert cleaned == SAMPLE_PNG_B64
        assert err is None

    def test_invalid_base64_string(self):
        is_valid, _, err = validate_base64_image("not_a_valid_base64_!!!")
        assert is_valid is False
        assert "Invalid base64" in err

    def test_empty_string(self):
        is_valid, _, err = validate_base64_image("")
        assert is_valid is False
        assert "empty" in err

    def test_oversized_image_rejected(self):
        # Create oversized mock base64
        oversized_bytes = b"0" * (MAX_IMAGE_BYTES + 1024)
        oversized_b64 = base64.b64encode(oversized_bytes).decode("ascii")
        is_valid, _, err = validate_base64_image(oversized_b64)
        assert is_valid is False
        assert "exceeds maximum limit" in err


# ==============================================================================
# 2. VisionManager & Provider Isolation Tests
# ==============================================================================

class TestVisionManager:
    @pytest.mark.asyncio
    async def test_manager_handles_invalid_image(self):
        from app.vision.processor import VisionManager
        mgr = VisionManager(MockVisionProvider())
        res = await mgr.analyze_image("not_valid_b64")
        assert res.success is False
        assert "Invalid base64" in res.error

    @pytest.mark.asyncio
    async def test_manager_handles_unavailable_provider(self):
        from app.vision.processor import VisionManager
        mgr = VisionManager(None)
        res = await mgr.analyze_image(SAMPLE_PNG_B64)
        assert res.success is False
        assert "unavailable" in res.error.lower()

    @pytest.mark.asyncio
    async def test_manager_describe_scene_and_qa(self):
        from app.vision.processor import VisionManager
        provider = MockVisionProvider()
        mgr = VisionManager(provider)
        res1 = await mgr.describe_scene(SAMPLE_PNG_B64)
        assert res1.success is True
        assert "Describe what is visible" in provider.analyzed_prompts[0]

        res2 = await mgr.answer_about_image(SAMPLE_PNG_B64, "Where is the button?")
        assert res2.success is True
        assert provider.analyzed_prompts[1] == "Where is the button?"


# ==============================================================================
# 3. AnalyzeScreenTool Tests
# ==============================================================================

class TestAnalyzeScreenTool:
    def test_validation_rejects_malformed_args(self):
        tool = AnalyzeScreenTool()
        assert tool.validate_args({}) is False
        assert tool.validate_args({"image_data": ""}) is False
        assert tool.validate_args({"image_data": "invalid_base64_data"}) is False
        assert tool.validate_args({"image_data": SAMPLE_PNG_B64}) is True

    def test_unavailable_vision_provider_returns_clean_failure(self):
        tool = AnalyzeScreenTool()
        set_vision_provider(None)
        res = tool.execute(image_data=SAMPLE_PNG_B64)
        assert res.success is False
        assert "unavailable" in res.error.lower()

    def test_mock_vision_provider_execution(self):
        mock_provider = MockVisionProvider(
            VisionResult(
                success=True,
                summary="A browser window with a search bar and submit button.",
                elements=[
                    UIElement(type="input_field", label="Search", box=BoundingBox(x=100, y=50, width=200, height=30)),
                    UIElement(type="button", label="Submit", box=BoundingBox(x=310, y=50, width=80, height=30)),
                ],
                extracted_text=["Search Google", "Submit"],
            )
        )
        set_vision_provider(mock_provider)
        tool = AnalyzeScreenTool()
        res = tool.execute(image_data=SAMPLE_PNG_B64, prompt="What buttons are visible?")
        assert res.success is True
        assert res.data["summary"] == "A browser window with a search bar and submit button."
        assert len(res.data["elements"]) == 2
        assert res.data["elements"][0]["label"] == "Search"
        assert len(mock_provider.analyzed_prompts) == 1
        assert mock_provider.analyzed_prompts[0] == "What buttons are visible?"


# ==============================================================================
# 3. Vision REST Endpoint (/api/v1/vision/analyze) Tests
# ==============================================================================

class TestVisionApiEndpoint:
    def test_vision_endpoint_unavailable_provider(self, monkeypatch):
        # Ensure lifespan does not configure a live OpenRouterVisionProvider from local .env
        mock_settings = get_settings().model_copy(update={"openrouter_api_key": None})
        monkeypatch.setattr("app.main.get_settings", lambda: mock_settings)
        app = create_app()
        with TestClient(app) as client:
            resp = client.post("/api/v1/vision/analyze", json={"image_data": SAMPLE_PNG_B64})
            assert resp.status_code == 200
            data = resp.json()
            assert data["success"] is False
            assert "unavailable" in data["error"].lower()

    def test_vision_endpoint_success(self, monkeypatch):
        # Prevent lifespan from overwriting the mock vision provider using local .env
        mock_settings = get_settings().model_copy(update={"openrouter_api_key": None})
        monkeypatch.setattr("app.main.get_settings", lambda: mock_settings)
        mock_provider = MockVisionProvider(
            VisionResult(
                success=True,
                summary="Terminal window with logs.",
                elements=[],
                extracted_text=["INFO: Server started"],
            )
        )
        set_vision_provider(mock_provider)
        app = create_app()
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/vision/analyze",
                json={"image_data": SAMPLE_DATA_URI, "prompt": "Describe scene"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["success"] is True
            assert data["summary"] == "Terminal window with logs."
            assert data["extracted_text"] == ["INFO: Server started"]

    def test_vision_endpoint_malformed_image(self, monkeypatch):
        mock_settings = get_settings().model_copy(update={"openrouter_api_key": None})
        monkeypatch.setattr("app.main.get_settings", lambda: mock_settings)
        app = create_app()
        with TestClient(app) as client:
            resp = client.post("/api/v1/vision/analyze", json={"image_data": "invalid!!!"})
            assert resp.status_code == 422


# ==============================================================================
# 4. AgentCore Integration & Natural Response
# ==============================================================================

class TestAgentCoreVisionIntegration:
    @pytest.mark.asyncio
    async def test_agent_core_natural_vision_summary(self):
        mock_provider = MockVisionProvider(
            VisionResult(
                success=True,
                summary="I see a code editor open with a Python file and a terminal below it.",
                elements=[UIElement(type="window", label="Editor")],
                extracted_text=["def main():", "print('hello')"],
            )
        )
        set_vision_provider(mock_provider)

        class FakeProvider:
            name = "fake"
            async def generate(self, messages, *, model, tools=None):
                if len(messages) == 2:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="analyze_screen", args={"image_data": SAMPLE_PNG_B64}),),
                        model=model,
                    )
                return GenerateResponse(
                    content="I see a code editor open with a Python file and a terminal below it.",
                    tool_calls=(),
                    model=model,
                )

            async def aclose(self):
                pass

        agent, _, _ = _make_agent(FakeProvider())
        resp = await agent.handle_chat(ChatRequest(message="What is on my screen?"))
        assert "code editor" in resp.reply
        assert "[Tool result:" not in resp.reply
