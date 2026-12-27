"""Unit tests for JARVIS browser_control, read_browser_screen, and automation_workflow."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.tools.automation_workflow import AutomationWorkflowTool, WorkflowAutomationStore, run_workflow_steps
from app.tools.browser_control import BrowserControlTool
from app.tools.interface import ToolResult
from app.tools.read_browser_screen import ReadBrowserScreenTool
from app.vision.processor import MockVisionProvider, VisionResult, set_vision_provider

SAMPLE_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def test_browser_control_validation_and_open_url():
    tool = BrowserControlTool()
    assert tool.validate_args({"action": "new_tab"}) is True
    assert tool.validate_args({"action": "open_url", "url": "https://example.com"}) is True
    assert tool.validate_args({"action": "open_url", "url": "javascript:alert(1)"}) is False
    assert tool.validate_args({"action": "switch_tab", "index": 2}) is True
    assert tool.validate_args({"action": "switch_tab", "index": 12}) is False

    with patch("app.tools.browser_control.webbrowser.open_new_tab", return_value=True) as mock_tab:
        res = tool.execute(action="open_url", url="https://example.com")
        assert res.success is True
        mock_tab.assert_called_once_with("https://example.com")


def test_browser_control_list_tabs_uses_cdp_when_available():
    tool = BrowserControlTool()
    fake_tabs = [{"title": "GitHub", "url": "https://github.com", "id": "1", "source": "cdp"}]
    with patch("app.tools.browser_control._list_cdp_tabs", return_value=fake_tabs):
        res = tool.execute(action="list_tabs")
        assert res.success is True
        assert res.data["source"] == "cdp"
        assert res.data["count"] == 1


def test_read_browser_screen_answers_and_blocks_sensitive_queries():
    tool = ReadBrowserScreenTool()
    # Blocks sensitive queries
    res_sens = tool.execute(question="read my password and credit card on this page")
    assert res_sens.success is False
    assert "privacy" in res_sens.error.lower()

    set_vision_provider(
        MockVisionProvider(
            VisionResult(
                success=True,
                summary="This is a GitHub repo. Suggestions: 1) Check open PRs, 2) Review README.",
                elements=[],
                extracted_text=["GitHub", "password=supersecret"],
            )
        )
    )
    try:
        with patch(
            "app.tools.read_browser_screen._capture_browser_window_base64",
            return_value=(True, SAMPLE_PNG_B64, "GitHub - Google Chrome", (1280, 720), None),
        ), patch("app.tools.read_browser_screen._list_cdp_tabs", return_value=[]):
            res = tool.execute(question="what is this page?")
            assert res.success is True
            assert "GitHub" in res.data["summary"]
            assert "supersecret" not in " ".join(res.data["extracted_text"])
    finally:
        set_vision_provider(None)


def test_automation_workflow_store_retries_and_dry_run(tmp_path):
    store = WorkflowAutomationStore(db_path=tmp_path / "rpa.db")
    calls = []

    def fake_exec(step):
        calls.append(step["type"])
        if step["type"] == "flaky" or step.get("label") == "flaky":
            return ToolResult(success=len(calls) >= 2, tool="wait")
        return ToolResult(success=True, tool=step["type"])

    tool = AutomationWorkflowTool(store=store, executor=fake_exec)
    steps = [
        {"type": "open_url", "url": "https://example.com", "label": "open site"},
        {"type": "wait", "seconds": 0, "retries": 1, "label": "flaky"},
    ]
    assert tool.execute(action="save", name="morning", steps=steps).success is True
    assert tool.execute(action="list").data["count"] == 1

    dry = tool.execute(action="run", name="morning", dry_run=True)
    assert dry.success is True
    assert dry.data["dry_run"] is True
    assert len(calls) == 0

    run = tool.execute(action="run", name="morning")
    assert run.success is True
    assert run.data["completed_steps"] == 2
    assert tool.execute(action="delete", name="morning").success is True
