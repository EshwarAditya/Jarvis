import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.core import AgentCore
from app.agent.model_router import ModelRouter, load_models_catalog
from app.api.routes import chat as chat_route
from app.api.routes import conversations as conversations_route
from app.api.routes import memory as memory_route
from app.api.routes import health as health_route
from app.api.routes import tasks as tasks_route
from app.api.routes import vision as vision_route
from app.conversations.manager import ConversationManager
from app.core.config import MODEL_CATALOG_PATH, get_settings
from app.providers.base import AIProvider, ProviderNotConfigured
from app.providers.factory import create_provider
from app.memory.manager import MemoryManager
from app.tools.confirmation import ConfirmationManager
from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("titan")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    catalog = load_models_catalog(MODEL_CATALOG_PATH)
    provider: AIProvider | None = None
    try:
        provider = create_provider(settings)
    except ProviderNotConfigured as exc:
        logger.warning("AI provider not configured: %s", exc)

    vision_provider = None
    if settings.openrouter_api_key is not None and settings.openrouter_api_key.get_secret_value():
        try:
            from app.vision.openrouter import OpenRouterVisionProvider
            from app.vision.processor import set_vision_provider

            vision_provider = OpenRouterVisionProvider(
                api_key=settings.openrouter_api_key.get_secret_value(),
                model=getattr(settings, "openrouter_vision_model", "google/gemini-2.0-flash-exp:free"),
                base_url=settings.openrouter_base_url,
                timeout=settings.request_timeout_seconds,
                fallback_models=getattr(settings, "openrouter_fallback_list", None),
            )
            set_vision_provider(vision_provider)
            logger.info("Configured active vision provider: %s", vision_provider.name)
        except Exception as v_exc:
            logger.warning("Failed to initialize vision provider: %s", v_exc)

    model_router = ModelRouter(settings, catalog, provider)
    conversations = ConversationManager(settings)
    memory = MemoryManager()
    confirmation_manager = ConfirmationManager(
        expires_seconds=float(getattr(settings, "confirmation_expires_seconds", 120))
    )

    tool_registry = ToolRegistry()
    from app.tools.calculator import CalculatorTool
    from app.tools.time import TimeTool
    from app.tools.open_url import OpenUrlTool
    from app.tools.search_web import SearchWebTool
    from app.tools.open_application import OpenApplicationTool
    from app.tools.list_windows import ListWindowsTool
    from app.tools.focus_window import FocusWindowTool
    from app.tools.open_folder import OpenFolderTool
    from app.tools.desktop_input import (
        MouseMoveTool,
        MouseClickTool,
        MouseDragTool,
        MouseScrollTool,
        KeyboardTypeTool,
        KeyboardPressKeyTool,
        KeyboardHotkeyTool,
    )
    from app.tools.analyze_screen import AnalyzeScreenTool
    from app.tools.locate_element import LocateElementTool
    from app.tools.click_element import ClickElementTool
    from app.tools.verify_action import VerifyActionTool
    from app.tools.fetch_web_page import FetchWebPageTool
    from app.tools.desktop_status import DesktopStatusTool
    from app.tools.take_screenshot import TakeScreenshotTool
    from app.tools.close_window import CloseWindowTool
    from app.tools.volume_control import VolumeControlTool
    from app.tools.brightness_control import BrightnessControlTool
    from app.tools.device_discovery import DeviceDiscoveryTool
    from app.tools.media_control import MediaControlTool
    from app.tools.window_control import WindowControlTool
    from app.tools.system_info import SystemInfoTool
    from app.tools.clipboard_tool import ClipboardTool
    from app.tools.file_tools import (
        ListFilesTool,
        OpenFileTool,
        ReadTextFileTool,
        WriteTextFileTool,
        SearchFilesTool,
    )
    from app.tools.browser_control import BrowserControlTool
    from app.tools.read_browser_screen import ReadBrowserScreenTool
    from app.tools.automation_workflow import AutomationWorkflowTool
    from app.tools.skills import SkillManagerTool
    from app.tools.doctor import DoctorTool
    from app.tools.timers import TimerTool

    tool_registry.register(CalculatorTool)
    tool_registry.register(TimeTool)
    tool_registry.register(OpenUrlTool)
    tool_registry.register(SearchWebTool)
    tool_registry.register(BrowserControlTool)
    tool_registry.register(ReadBrowserScreenTool)
    tool_registry.register(AutomationWorkflowTool)
    tool_registry.register(SkillManagerTool)
    tool_registry.register(DoctorTool)
    tool_registry.register(TimerTool)
    tool_registry.register(OpenApplicationTool)
    tool_registry.register(ListWindowsTool)
    tool_registry.register(FocusWindowTool)
    tool_registry.register(CloseWindowTool)
    tool_registry.register(WindowControlTool)
    tool_registry.register(VolumeControlTool)
    tool_registry.register(MediaControlTool)
    tool_registry.register(BrightnessControlTool)
    tool_registry.register(DeviceDiscoveryTool)
    tool_registry.register(SystemInfoTool)
    tool_registry.register(ClipboardTool)
    tool_registry.register(OpenFolderTool)
    tool_registry.register(ListFilesTool)
    tool_registry.register(OpenFileTool)
    tool_registry.register(ReadTextFileTool)
    tool_registry.register(WriteTextFileTool)
    tool_registry.register(SearchFilesTool)
    tool_registry.register(MouseMoveTool)
    tool_registry.register(MouseClickTool)
    tool_registry.register(MouseDragTool)
    tool_registry.register(MouseScrollTool)
    tool_registry.register(KeyboardTypeTool)
    tool_registry.register(KeyboardPressKeyTool)
    tool_registry.register(KeyboardHotkeyTool)
    tool_registry.register(AnalyzeScreenTool)
    tool_registry.register(LocateElementTool)
    tool_registry.register(ClickElementTool)
    tool_registry.register(VerifyActionTool)
    tool_registry.register(FetchWebPageTool)
    tool_registry.register(DesktopStatusTool)
    tool_registry.register(TakeScreenshotTool)
    tool_manager = ToolManager(tool_registry)

    app.state.model_router = model_router
    app.state.conversations = conversations
    app.state.confirmation_manager = confirmation_manager
    app.state.agent = AgentCore(
        model_router,
        settings,
        conversations,
        memory=memory,
        tool_manager=tool_manager,
        confirmation_manager=confirmation_manager,
    )
    logger.info(
        "TITAN backend ready (provider=%s, tools=%s)",
        provider.name if provider else "not configured",
        ",".join(tool_registry.list_tools().keys()),
    )
    yield
    if provider is not None:
        await provider.aclose()
    if vision_provider is not None:
        await vision_provider.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="TITAN API", version=settings.app_version, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_route.router, prefix="/api/v1")
    app.include_router(chat_route.router, prefix="/api/v1")
    app.include_router(memory_route.router, prefix="/api/v1")
    app.include_router(conversations_route.router, prefix="/api/v1")
    app.include_router(tasks_route.router, prefix="/api/v1")
    app.include_router(vision_route.router, prefix="/api/v1")

    @app.get("/", tags=["meta"])
    async def root() -> dict:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs_url": "/docs",
            "health_url": "/api/v1/health",
        }

    return app


app = create_app()