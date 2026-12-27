"""Tests for HuggingGPT-inspired DAG task planner, EasyTool formatter, and /api/v1/tasks routes."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.agent.task_planner import (
    TaskNode,
    execute_plan,
    format_concise_tool_instructions,
    plan_request,
    topological_order,
)
from app.core.config import get_settings
from app.main import create_app


def test_plan_request_decomposes_compound_task_into_dag():
    plan = plan_request("open chrome and then read browser screen and then check battery")
    assert len(plan.nodes) == 3
    assert plan.nodes[0].task == "open_application"
    assert plan.nodes[0].dep == [-1]
    assert plan.nodes[1].task == "read_browser_screen"
    assert plan.nodes[1].dep == [0]
    assert plan.nodes[2].task == "system_info"
    assert plan.nodes[2].dep == [1]


def test_execute_plan_substitutes_generated_placeholders():
    from app.agent.task_planner import TaskPlan

    plan = TaskPlan(
        original_request="chain",
        nodes=[
            TaskNode(id=0, task="step_a", description="produce", dep=[-1], args={}),
            TaskNode(id=1, task="step_b", description="consume", dep=[0], args={"text": "got <GENERATED>-0"}),
        ],
        summary="chain",
    )
    seen = {}

    def runner(node, args):
        seen[node.id] = args
        return "HELLO" if node.id == 0 else args["text"]

    report = execute_plan(plan, runner)
    assert report["success"] is True
    assert seen[1]["text"] == "got HELLO"


def test_topological_order_detects_cycles():
    nodes = [
        TaskNode(id=0, task="a", description="a", dep=[1]),
        TaskNode(id=1, task="b", description="b", dep=[0]),
    ]
    with pytest.raises(ValueError, match="Cycle detected"):
        topological_order(nodes)


def test_tasks_api_endpoints(monkeypatch):
    mock_settings = get_settings().model_copy(update={"openrouter_api_key": None})
    monkeypatch.setattr("app.main.get_settings", lambda: mock_settings)
    app = create_app()
    with TestClient(app) as client:
        r_plan = client.post("/api/v1/tasks/plan", json={"request": "open notepad and then check battery"})
        assert r_plan.status_code == 200
        assert len(r_plan.json()["tasks"]) == 2

        r_tools = client.get("/api/v1/tasks/tools-concise")
        assert r_tools.status_code == 200
        assert r_tools.json()["count"] >= 35
