import pytest
from unittest.mock import AsyncMock, patch

from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter
from app.conversations.manager import ConversationManager
from app.core.config import Settings
from app.memory.manager import MemoryManager
from app.models.schemas import ChatRequest
from app.providers.base import GenerateResponse, ToolCall
from app.tools.confirmation import ConfirmationManager
from app.tools.manager import ToolManager
from app.tools.registry import ToolRegistry
from app.tools.take_screenshot import TakeScreenshotTool
from app.vision.processor import ScreenObservation, set_vision_provider, VisionResult, MockVisionProvider

SAMPLE_B64_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


@pytest.fixture
def agent_env():
    settings = Settings(openrouter_model="openrouter/free")
    catalog = {"default_model": "openrouter/free"}
    provider = AsyncMock()
    provider.name = "openrouter"

    model_router = ModelRouter(settings, catalog, provider)
    conversations = ConversationManager(settings)
    memory = MemoryManager()
    confirmation_mgr = ConfirmationManager(expires_seconds=120)

    registry = ToolRegistry()
    registry.register(TakeScreenshotTool)
    tool_mgr = ToolManager(registry)

    agent = AgentCore(
        model_router=model_router,
        settings=settings,
        conversations=conversations,
        memory=memory,
        tool_manager=tool_mgr,
        confirmation_manager=confirmation_mgr,
    )
    return agent, provider, conversations


@pytest.mark.asyncio
async def test_screen_vision_command_flow(agent_env):
    """When user asks 'What is on my screen?', take_screenshot is executed and vision analysis spoken."""
    agent, mock_provider, conversations = agent_env

    # Configure mock vision provider
    mock_vision = MockVisionProvider(
        predefined_result=VisionResult(
            success=True,
            summary="You are viewing a Python code editor with a function called run_screen_diagnostic.",
            elements=[],
            extracted_text=["def run_screen_diagnostic():"],
        )
    )
    set_vision_provider(mock_vision)

    mock_provider.generate = AsyncMock(
        side_effect=[
            # Pass 1: LLM decides to call take_screenshot
            GenerateResponse(
                content="",
                tool_calls=(ToolCall(name="take_screenshot", args={"prompt": "What is on my screen?"}),),
                model="openrouter/free",
            ),
            # Pass 2: LLM summarizes the tool observation
            GenerateResponse(
                content="You are currently looking at a Python code editor containing the run_screen_diagnostic function.",
                tool_calls=(),
                model="openrouter/free",
            ),
        ]
    )

    with patch("app.tools.take_screenshot._capture_screen_base64", return_value=(True, SAMPLE_B64_PNG, 1920, 1080, None)), \
         patch("app.tools.take_screenshot._get_active_window_info", return_value=("Visual Studio Code", ["Visual Studio Code"])):
        resp = await agent.handle_chat(
            ChatRequest(message="Hey TITAN, what's on my screen?", conversation_id=None)
        )

    assert "Python code editor" in resp.reply
    assert mock_provider.generate.call_count == 2
    # Verify observation was recorded in short term context
    conv = conversations.get_or_create(resp.conversation_id)
    assert conv.short_term_context.last_tool == "take_screenshot"


@pytest.mark.asyncio
async def test_non_screen_ordinary_queries_do_not_capture(agent_env):
    """Ordinary requests like 'What is Python?' or 'Tell me a joke' do not call take_screenshot."""
    agent, mock_provider, _ = agent_env

    mock_provider.generate = AsyncMock(
        return_value=GenerateResponse(
            content="Python is a high-level, interpreted programming language known for its readability.",
            tool_calls=(),
            model="openrouter/free",
        )
    )

    with patch("app.tools.take_screenshot._capture_screen_base64") as mock_capture:
        resp = await agent.handle_chat(
            ChatRequest(message="What is Python?", conversation_id=None)
        )
        assert mock_capture.call_count == 0
        assert "high-level, interpreted" in resp.reply
