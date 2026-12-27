"""Tests for OpenJarvis-inspired SkillManagerTool, built-in skills, and /api/v1/tasks/skills."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.tools.skills import SkillManagerTool, get_catalog_xml, run_skill


def test_catalog_xml_and_builtin_skills(tmp_path):
    xml = get_catalog_xml()
    assert "<available_skills>" in xml
    assert 'name="daily-digest"' in xml

    # Create sample files for organizer, deduplicator, backup, compare
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    c = tmp_path / "c.txt"
    a.write_text("line1\nTODO: buy milk\n", encoding="utf-8")
    b.write_text("line1\nTODO: buy milk\n", encoding="utf-8")
    c.write_text("line1\ndifferent line\n", encoding="utf-8")

    dupes = run_skill("file-deduplicator", {"path": str(tmp_path)})
    assert dupes["duplicate_group_count"] == 1

    todos = run_skill("todo-from-notes", {"path": str(a)})
    assert todos["todos"] == ["buy milk"]

    diff = run_skill("compare-docs", {"path_a": str(a), "path_b": str(c)})
    assert diff["identical"] is False and diff["diff_lines"] > 0

    org = run_skill("file-organizer", {"path": str(tmp_path), "dry_run": True})
    assert org["dry_run"] is True and org["count"] == 3

    bk = run_skill("backup-files", {"path": str(a), "backup_dir": str(tmp_path / "bk")})
    assert bk["backup"].endswith(".txt")

    notes = run_skill("meeting-notes", {"text": "We decided to ship Friday.\nAction: update docs"})
    assert len(notes["decisions"]) == 1 and len(notes["action_items"]) == 1

    draft = run_skill("email-draft", {"to": "Alex", "subject": "Sync", "key_points": "Status update;Next steps"})
    assert "Hi Alex," in draft["body"]


def test_skills_api_endpoint(monkeypatch):
    mock_settings = get_settings().model_copy(update={"openrouter_api_key": None})
    monkeypatch.setattr("app.main.get_settings", lambda: mock_settings)
    app = create_app()
    with TestClient(app) as client:
        r = client.get("/api/v1/tasks/skills")
        assert r.status_code == 200
        assert r.json()["count"] == 8
