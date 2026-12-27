"""Unit tests for JARVIS PC-control upgrades: hotkey fix, new tools, vision fallback & privacy."""
from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.tools.clipboard_tool import ClipboardTool
from app.tools.input_controller import HOTKEY_KEYS_VK, WindowsCtypesInputBackend
from app.tools.media_control import MediaControlTool
from app.tools.system_info import SystemInfoTool
from app.tools.window_control import WindowControlTool
from app.vision.openrouter import OpenRouterVisionProvider
from app.vision.processor import MockVisionProvider, VisionResult, set_vision_provider
from app.main import create_app
from app.core.config import get_settings
from fastapi.testclient import TestClient


SAMPLE_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def test_windows_hotkey_supports_modifiers_and_letters():
    """Regression test: hotkey() must use HOTKEY_KEYS_VK (not SAFE_KEYS_VK)."""
    backend = WindowsCtypesInputBackend.__new__(WindowsCtypesInputBackend)
    pressed = []
    mock_user32 = MagicMock()
    mock_user32.keybd_event.side_effect = lambda vk, _scan, flags, _extra: pressed.append((vk, flags))
    backend._user32 = mock_user32

    assert backend.hotkey(["ctrl", "c"]) is True
    assert len(pressed) == 4
    assert pressed[0] == (HOTKEY_KEYS_VK["ctrl"], 0)
    assert pressed[1] == (HOTKEY_KEYS_VK["c"], 0)
    assert pressed[2] == (HOTKEY_KEYS_VK["c"], 0x0002)
    assert pressed[3] == (HOTKEY_KEYS_VK["ctrl"], 0x0002)


def test_media_control_validation_and_execution():
    tool = MediaControlTool()
    assert tool.validate_args({"action": "play_pause"}) is True
    assert tool.validate_args({"action": "volume_up", "steps": 3}) is True
    assert tool.validate_args({"action": "bad_action"}) is False
    assert tool.validate_args({"action": "volume_up", "steps": 99}) is False

    with patch("app.tools.media_control._send_vk", return_value=True) as mock_vk, \
         patch("app.tools.media_control.platform.system", return_value="Windows"):
        res = tool.execute(action="next")
        assert res.success is True
        assert mock_vk.called


def test_window_control_validation_and_show_desktop():
    tool = WindowControlTool()
    assert tool.validate_args({"action": "minimize", "target": "Notepad"}) is True
    assert tool.validate_args({"action": "show_desktop"}) is True
    assert tool.validate_args({"action": "explode"}) is False

    with patch("app.tools.window_control._send_win_d", return_value=True) as mock_win_d, \
         patch("app.tools.window_control.platform.system", return_value="Windows"):
        res = tool.execute(action="show_desktop")
        assert res.success is True
        assert mock_win_d.called


def test_system_info_returns_structured_status():
    tool = SystemInfoTool()
    res = tool.execute()
    assert res.success is True
    assert "os" in res.data
    assert "local_time" in res.data
    assert "battery" in res.data


def test_clipboard_tool_redacts_secrets_on_read():
    tool = ClipboardTool()
    assert tool.validate_args({"action": "read"}) is True
    assert tool.validate_args({"action": "write", "text": "hello"}) is True
    assert tool.validate_args({"action": "write"}) is False

    with patch("app.tools.clipboard_tool.platform.system", return_value="Windows"), \
         patch("app.tools.clipboard_tool._read_clipboard_windows", return_value="password=mysecret123"):
        res = tool.execute(action="read")
        assert res.success is True
        assert "mysecret123" not in res.data["text"]
        assert "REDACTED" in res.data["text"]


@pytest.mark.asyncio
async def test_openrouter_vision_falls_back_on_503_and_handles_401():
    provider = OpenRouterVisionProvider(
        api_key="fake",
        model="primary:free",
        fallback_models=["backup:free"],
    )
    resp_503 = MagicMock(status_code=503, text="unavailable")
    resp_200 = MagicMock(
        status_code=200,
        json=lambda: {
            "choices": [{"message": {"content": '{"summary": "Notepad open", "elements": [], "extracted_text": []}'}}]
        },
    )
    fake_client = MagicMock(is_closed=False)
    fake_client.post = AsyncMock(side_effect=[resp_503, resp_200])
    provider._client = fake_client

    res = await provider.analyze_image(SAMPLE_PNG_B64, "what is on screen?")
    assert res.success is True
    assert res.summary == "Notepad open"
    assert fake_client.post.await_count == 2

    # 401 should fail immediately with clear message (no retry)
    resp_401 = MagicMock(status_code=401, text="User not found")
    fake_client.post = AsyncMock(return_value=resp_401)
    res_401 = await provider.analyze_image(SAMPLE_PNG_B64, "test")
    assert res_401.success is False
    assert "401" in res_401.error
    assert fake_client.post.await_count == 1


def test_vision_api_blocks_sensitive_prompts(monkeypatch):
    mock_settings = get_settings().model_copy(update={"openrouter_api_key": None})
    monkeypatch.setattr("app.main.get_settings", lambda: mock_settings)
    set_vision_provider(MockVisionProvider(VisionResult(success=True, summary="secret")))
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/vision/analyze",
            json={"image_data": SAMPLE_PNG_B64, "prompt": "read my password and credit card"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is False
        assert "privacy" in data["error"].lower()


def test_prompt_enhancer_auto_detects_work_types():
    from app.agent.prompt_enhancer import enhance_user_prompt

    e_msg = enhance_user_prompt("message furqaan on whatsapp saying hello")
    assert e_msg.work_type == "messaging"
    assert "[Auto-detected work type: messaging]" in e_msg.context_note

    e_file = enhance_user_prompt("list files in my downloads folder")
    assert e_file.work_type == "file_ops"

    e_rpa = enhance_user_prompt("automate my morning routine")
    assert e_rpa.work_type == "rpa_workflow"

    e_gen = enhance_user_prompt("tell me a short joke")
    assert e_gen.work_type == "general_qa"

