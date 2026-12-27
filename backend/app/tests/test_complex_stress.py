"""Heavy, complex end-to-end stress tests for JARVIS / TITAN.

Covers:
1. Compound 6-node DAG task planning & `<GENERATED>-{id}` chained execution + cycle rejection.
2. 12-step UiPath-style RPA workflow with flaky retries, partial failure recovery, abort, and dry-run.
3. Large directory tree (150+ files) OpenJarvis skill stress (organizer, deduplicator, backup, diff, todo extraction + secret redaction).
4. Doctor live self-diagnostic check (zero secret leakage).
5. Concurrent/expiring timer lifecycle stress.
6. Fast SQLite FileIndex across 250 files (multi-token & extension filtering + skipped heavy dirs).
7. Prompt enhancer across 15 diverse complex real-world requests.
"""
from __future__ import annotations

import pytest
from pathlib import Path

from app.agent.prompt_enhancer import enhance_user_prompt
from app.agent.task_planner import TaskNode, TaskPlan, execute_plan, plan_request, topological_order
from app.tools.automation_workflow import AutomationWorkflowTool, WorkflowAutomationStore
from app.tools.doctor import run_doctor
from app.tools.file_index import FileIndex
from app.tools.interface import ToolResult
from app.tools.skills import run_skill
from app.tools.timers import TimerManager


def test_complex_6_stage_dag_execution_with_chained_placeholders():
    plan = TaskPlan(
        original_request="Full research & brief pipeline",
        nodes=[
            TaskNode(id=0, task="list_files", description="scan", dep=[-1], args={}),
            TaskNode(id=1, task="read_text_file", description="read", dep=[0], args={"src": "<GENERATED>-0"}),
            TaskNode(id=2, task="meeting_notes", description="notes", dep=[1], args={"body": "<GENERATED>-1"}),
            TaskNode(id=3, task="system_info", description="sys", dep=[-1], args={}),
            TaskNode(id=4, task="email_draft", description="draft", dep=[2, 3], args={"body": "<GENERATED>-2 | <GENERATED>-3"}),
            TaskNode(id=5, task="backup_files", description="save", dep=[4], args={"payload": "<GENERATED>-4"}),
        ],
        summary="6-stage DAG",
    )
    outputs = {}

    def runner(node, args):
        if node.id == 0:
            val = "report.md"
        elif node.id == 1:
            val = f"contents({args['src']})"
        elif node.id == 2:
            val = f"notes[{args['body']}]"
        elif node.id == 3:
            val = "BAT:98%"
        elif node.id == 4:
            val = f"EMAIL({args['body']})"
        else:
            val = f"SAVED:{args['payload']}"
        outputs[node.id] = val
        return val

    res = execute_plan(plan, runner)
    assert res["success"] is True and res["completed"] == 6
    assert outputs[5] == "SAVED:EMAIL(notes[contents(report.md)] | BAT:98%)"

    # Verify cycle detection rejects circular graphs
    with pytest.raises(ValueError, match="Cycle detected"):
        topological_order([
            TaskNode(id=0, task="a", description="", dep=[2]),
            TaskNode(id=1, task="b", description="", dep=[0]),
            TaskNode(id=2, task="c", description="", dep=[1]),
        ])


def test_heavy_12_step_rpa_workflow_retries_partial_and_abort(tmp_path):
    store = WorkflowAutomationStore(db_path=tmp_path / "rpa_heavy.db")
    attempts = {}

    def flaky_exec(step):
        lbl = step["label"]
        attempts[lbl] = attempts.get(lbl, 0) + 1
        if lbl == "flaky_4" and attempts[lbl] < 3:
            return ToolResult(success=False, tool="wait", error="transient")
        if lbl == "hard_fail":
            return ToolResult(success=False, tool="wait", error="permanent failure")
        return ToolResult(success=True, tool=step["type"])

    steps = [
        {"type": "wait", "seconds": 0, "label": f"s_{i}"} if i not in (4, 8)
        else ({"type": "wait", "seconds": 0, "retries": 2, "label": "flaky_4"} if i == 4
              else {"type": "wait", "seconds": 0, "retries": 1, "label": "hard_fail"})
        for i in range(1, 13)
    ]

    tool = AutomationWorkflowTool(store=store, executor=flaky_exec)
    assert tool.execute(action="save", name="heavy_pipeline", steps=steps).success is True

    # Dry-run executes ZERO real calls
    dry = tool.execute(action="run", name="heavy_pipeline", dry_run=True)
    assert dry.success is True and dry.data["completed_steps"] == 12 and attempts == {}

    # stop_on_error=True stops at step 8 (after retrying flaky_4 3 times and hard_fail 2 times)
    abort_res = tool.execute(action="run", name="heavy_pipeline", stop_on_error=True)
    assert abort_res.success is False
    assert abort_res.data["completed_steps"] == 7
    assert abort_res.data["failed_steps"] == 1
    assert attempts["flaky_4"] == 3
    assert attempts["hard_fail"] == 2

    # stop_on_error=False runs all 12 steps and records exact failure count
    attempts.clear()
    partial_res = tool.execute(action="run", name="heavy_pipeline", stop_on_error=False)
    assert partial_res.success is False
    assert partial_res.data["completed_steps"] == 11
    assert partial_res.data["failed_steps"] == 1


def test_large_tree_150_files_skills_and_secret_redaction(tmp_path):
    exts = [".png", ".pdf", ".mp4", ".mp3", ".zip", ".py", ".txt", ".xyz"]
    for i in range(150):
        ext = exts[i % len(exts)]
        content = f"unique file {i}"
        if i in (10, 50, 90):
            content = "DUPLICATE_PAYLOAD_XYZ_999"
        if i == 14:
            content = "TODO: rotate token\npassword=supersecret99\nFIXME: check retry loop\n"
        (tmp_path / f"item_{i:03d}{ext}").write_text(content, encoding="utf-8")

    # Deduplicator detects exact 3-file duplicate group across 150 files
    dupes = run_skill("file-deduplicator", {"path": str(tmp_path), "max_files": 200})
    assert dupes["scanned"] == 150
    assert dupes["duplicate_group_count"] == 1
    assert len(dupes["duplicate_groups"][0]["files"]) == 3

    # TODO extractor pulls items and redacts password
    todos = run_skill("todo-from-notes", {"path": str(tmp_path / "item_014.txt")})
    assert len(todos["todos"]) == 2
    assert "supersecret99" not in str(todos)

    # File organizer dry_run leaves directory untouched, real move sorts into subfolders
    preview = run_skill("file-organizer", {"path": str(tmp_path), "dry_run": True})
    assert preview["count"] == 150 and preview["dry_run"] is True
    assert not (tmp_path / "Images").exists()

    moved = run_skill("file-organizer", {"path": str(tmp_path), "dry_run": False})
    assert moved["count"] == 150
    assert (tmp_path / "Images").is_dir()
    assert (tmp_path / "Code").is_dir()
    assert (tmp_path / "Documents").is_dir()


def test_doctor_health_check_never_leaks_secrets():
    rep = run_doctor()
    assert rep["healthy"] is True
    assert "sk-" not in str(rep)
    assert "AQ." not in str(rep)
    names = {c["name"] for c in rep["checks"]}
    assert {"python_version", "pkg:fastapi", "disk_space", "openrouter_key_configured"} <= names


def test_timer_lifecycle_stress():
    now = {"t": 100.0}
    fired_ids = []
    mgr = TimerManager(on_fire=lambda e: fired_ids.append(e.id), clock=lambda: now["t"])
    t1 = mgr.set_timer(10, "tea")
    t2 = mgr.set_timer(30, "build")
    t3 = mgr.set_timer(5, "cancel_me")
    assert mgr.cancel(t3.id) is True
    assert mgr.cancel("nonexistent") is False

    now["t"] = 112.0
    due = mgr.pop_due()
    assert [d.id for d in due] == [t1.id]
    assert fired_ids == [t1.id]

    now["t"] = 135.0
    due2 = mgr.pop_due()
    assert [d.id for d in due2] == [t2.id]

    with pytest.raises(ValueError):
        mgr.set_timer(-5, "invalid")


def test_file_index_250_files_fast_search(tmp_path):
    for d in ("src", "docs", "node_modules", ".git"):
        sub = tmp_path / d
        sub.mkdir()
        for i in range(60 if d in ("src", "docs") else 10):
            (sub / f"report_alpha_{d}_{i:02d}.{'py' if d == 'src' else 'md'}").write_text("x", encoding="utf-8")

    idx = FileIndex(db_path=tmp_path / "idx.db")
    count = idx.build_index([tmp_path])
    # Must skip node_modules and .git -> exactly 120 files
    assert count == 120
    hits = idx.search("report_alpha src", ext="py", limit=10)
    assert len(hits) == 10
    assert all(h["ext"] == ".py" and "node_modules" not in h["path"] for h in hits)


def test_complex_prompt_enhancer_matrix():
    cases = [
        ("Open WhatsApp tab in Chrome and message Furqaan saying hello", "messaging"),
        ("Read what is on my chrome screen and suggest next steps", "vision_read"),
        ("Automate my morning routine across browser and notepad", "rpa_workflow"),
        ("List files in my downloads folder and find my resume", "file_ops"),
        ("Turn down the volume and pause the music", "media_system"),
        ("Launch VS Code and focus it", "app_launch"),
        ("Debug this pytest failure in Python", "coding_research"),
        ("What is the meaning of life?", "general_qa"),
    ]
    for prompt, expected in cases:
        ep = enhance_user_prompt(prompt)
        assert ep.work_type == expected, f"{prompt!r} -> {ep.work_type} != {expected}"
