"""Tests for JARVIS file tools and write-overwrite safety confirmation."""
from __future__ import annotations

from app.tools.file_tools import (
    ListFilesTool,
    ReadTextFileTool,
    SearchFilesTool,
    WriteTextFileTool,
)
from app.tools.safety import evaluate_action_risk


def test_file_tools_write_list_read_search(tmp_path):
    target = tmp_path / "notes.txt"
    w = WriteTextFileTool()
    # New file does not require overwrite confirmation
    is_risky, _, _ = evaluate_action_risk("write_text_file", {"path": str(target), "content": "hi"})
    assert is_risky is False

    res_w = w.execute(path=str(target), content="hello world password=secretpass")
    assert res_w.success is True

    # Overwriting existing file DOES trigger confirmation
    is_risky, reason, _ = evaluate_action_risk("write_text_file", {"path": str(target), "content": "new"})
    assert is_risky is True and "Overwriting" in reason

    res_l = ListFilesTool().execute(path=str(tmp_path))
    assert res_l.success is True
    assert any(e["name"] == "notes.txt" for e in res_l.data["entries"])

    res_r = ReadTextFileTool().execute(path=str(target))
    assert res_r.success is True
    assert "hello world" in res_r.data["content"]
    assert "secretpass" not in res_r.data["content"]
    assert "REDACTED" in res_r.data["content"]

    res_s = SearchFilesTool().execute(query="notes", path=str(tmp_path))
    assert res_s.success is True
    assert res_s.data["count"] == 1
