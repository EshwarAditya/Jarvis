"""Focused tests for Phase 9A: Screen Vision (take_screenshot tool)."""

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
from app.tools.take_screenshot import TakeScreenshotTool, _capture_screen_base64
from app.vision.processor import (
    BoundingBox,
    MockVisionProvider,
    UIElement,
    VisionResult,
    set_vision_provider,
)

SAMPLE_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


@pytest.fixture(autouse=True)
def clean_vision_state():
    set_vision_provider(None)
    yield
    set_vision_provider(None)


def _make_agent(fake_provider):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    conv_mgr = ConversationManager(settings)
    mem = MemoryManager()
    reg = ToolRegistry()
    reg.register(TakeScreenshotTool)
    mgr = ToolManager(reg)
    router = ModelRouter(settings, catalog, fake_provider)
    agent = AgentCore(router, settings, conv_mgr, memory=mem, tool_manager=mgr)
    return agent, conv_mgr


class TestTakeScreenshotTool:
    # ------------------------------------------------------------------
    # 1. Validation & Schema Tests
    # ------------------------------------------------------------------
    def test_schema_and_arguments_validation(self):
        tool = TakeScreenshotTool()
        assert tool.validate_args({}) is True
        assert tool.validate_args({"prompt": "What error is on screen?"}) is True
        assert tool.validate_args({"prompt": 123}) is False
        assert tool.validate_args({"invalid_key": "val"}) is False

    # ------------------------------------------------------------------
    # 2. Unavailable Provider Handling
    # ------------------------------------------------------------------
    def test_unavailable_vision_provider_fails_safely(self):
        tool = TakeScreenshotTool()
        set_vision_provider(None)
        res = tool.execute()
        assert res.success is False
        assert "unavailable" in res.error.lower()

    # ------------------------------------------------------------------
    # 3. Successful Screen Capture & Structured Analysis
    # ------------------------------------------------------------------
    def test_successful_screenshot_analysis(self):
        mock_provider = MockVisionProvider(
            VisionResult(
                success=True,
                summary="A terminal showing Python 3.12 active and a code editor.",
                elements=[
                    UIElement(type="window", label="Terminal", box=BoundingBox(x=100, y=100, width=600, height=400)),
                ],
                extracted_text=["Python 3.12.0", "Type 'help()' for more info."],
            )
        )
        set_vision_provider(mock_provider)
        tool = TakeScreenshotTool()

        with patch("app.tools.take_screenshot._capture_screen_base64", return_value=(True, SAMPLE_PNG_B64, 1920, 1080, None)), \
             patch("app.tools.take_screenshot._get_active_window_info", return_value=("Visual Studio Code", ["Visual Studio Code", "Terminal"])):
            res = tool.execute(prompt="What version of Python is shown?")
            assert res.success is True
            assert "Python 3.12 active" in res.data["summary"]
            assert res.data["active_window"] == "Visual Studio Code"
            assert res.data["screen_width"] == 1920
            assert res.data["screen_height"] == 1080
            assert len(res.data["extracted_text"]) == 2
            assert mock_provider.analyzed_prompts[0] == "What version of Python is shown?"

    # ------------------------------------------------------------------
    # 4. Screen Capture Failure Gracefully Handled
    # ------------------------------------------------------------------
    def test_screen_capture_failure_gracefully_handled(self):
        set_vision_provider(MockVisionProvider())
        tool = TakeScreenshotTool()

        with patch("app.tools.take_screenshot._capture_screen_base64", return_value=(False, "", 1920, 1080, "Screen capture permission denied")), \
             patch("app.tools.take_screenshot._get_active_window_info", return_value=(None, [])):
            res = tool.execute()
            assert res.success is False
            assert "permission denied" in res.error.lower() or "unable to capture" in res.error.lower()

    # ------------------------------------------------------------------
    # 5. AgentCore Integration & Natural Responses
    # ------------------------------------------------------------------
    @pytest.mark.asyncio
    async def test_agent_core_screen_vision_chat_flow(self):
        mock_provider = MockVisionProvider(
            VisionResult(
                success=True,
                summary="You have a syntax error on line 42 of main.py: unexpected EOF while parsing.",
            )
        )
        set_vision_provider(mock_provider)

        class FakeProvider:
            name = "fake"
            calls = 0
            async def generate(self, messages, *, model, tools=None):
                self.calls += 1
                if self.calls == 1:
                    return GenerateResponse(
                        content="",
                        tool_calls=(ToolCall(name="take_screenshot", args={"prompt": "Read the error"}),),
                        model=model,
                    )
                return GenerateResponse(
                    content="You have a syntax error on line 42 of main.py: unexpected EOF while parsing.",
                    tool_calls=(),
                    model=model,
                )
            async def aclose(self): pass

        agent, _ = _make_agent(FakeProvider())
        with patch("app.tools.take_screenshot._capture_screen_base64", return_value=(True, SAMPLE_PNG_B64, 1920, 1080, None)), \
             patch("app.tools.take_screenshot._get_active_window_info", return_value=("Editor", ["Editor"])):
            resp = await agent.handle_chat(ChatRequest(message="Look at my screen and read the error."))
            assert "syntax error on line 42" in resp.reply
            assert "[Tool result:" not in resp.reply

    # ------------------------------------------------------------------
    # 6. ScreenObservation Caching & Coordinate Safety Tests (Phase 7B)
    # ------------------------------------------------------------------
    def test_screen_observation_cache_invalidation_and_coordinate_retrieval(self):
        from app.vision.processor import get_observation_cache, ScreenObservation
        cache = get_observation_cache()
        cache.invalidate()
        assert cache.get() is None

        obs = ScreenObservation(
            timestamp="2026-08-29T00:00:00Z",
            active_window="Notepad",
            visible_windows=["Notepad"],
            screen_width=1920,
            screen_height=1080,
            summary="Notepad window is active",
            elements=[
                UIElement(type="button", label="Save File", box=BoundingBox(x=100, y=50, width=80, height=30), confidence=0.95),
            ],
            extracted_text=["Hello world"],
            confidence=0.95,
        )
        cache.set(obs)
        cached = cache.get()
        assert cached is not None
        assert cached.active_window == "Notepad"

        # Coordinate safety
        el = cached.get_element_by_label("save file")
        assert el is not None
        assert el.box.x == 100
        assert el.box.y == 50

        # Fresh capture with vision provider invalidates cache and sets new observation
        set_vision_provider(MockVisionProvider())
        tool = TakeScreenshotTool()
        with patch("app.tools.take_screenshot._capture_screen_base64", return_value=(True, SAMPLE_PNG_B64, 1920, 1080, None)), \
             patch("app.tools.take_screenshot._get_active_window_info", return_value=("Calculator", ["Calculator"])):
            tool.execute()
            new_cached = cache.get()
            assert new_cached is not None
            assert new_cached.active_window == "Calculator"
