"""OpenJarvis-inspired SkillRegistry & built-in skills (zero new dependencies).

Adapts the `skills/` manifest + `<available_skills>` XML catalog + practical built-in
skills from OpenJarvis (`daily-digest`, `file-organizer`, `file-deduplicator`,
`todo-from-notes`, `compare-docs`, `backup-files`, `meeting-notes`, `email-draft`)
directly into TITAN's existing ToolInterface architecture.
"""
from __future__ import annotations

import difflib
import hashlib
import logging
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List

from .file_tools import resolve_user_path
from .interface import ToolInterface, ToolPermission, ToolResult
from .safety import redact_sensitive_data
from .system_info import SystemInfoTool

logger = logging.getLogger("titan.tools.skills")

_FILE_CATEGORIES: Dict[str, tuple[str, ...]] = {
    "Images": (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".ico"),
    "Documents": (".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".odt", ".ppt", ".pptx", ".xls", ".xlsx", ".csv"),
    "Videos": (".mp4", ".mkv", ".avi", ".mov", ".webm", ".wmv"),
    "Audio": (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"),
    "Archives": (".zip", ".rar", ".7z", ".tar", ".gz"),
    "Code": (".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".json", ".yaml", ".yml", ".toml", ".java", ".cpp", ".c", ".go", ".rs"),
}


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    params: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    runner: Callable[..., Dict[str, Any]] = field(compare=False, repr=False, default=lambda **_k: {})


def _categorize_ext(suffix: str) -> str:
    ext = suffix.lower()
    for cat, exts in _FILE_CATEGORIES.items():
        if ext in exts:
            return cat
    return "Other"


def _skill_daily_digest(**_kwargs) -> Dict[str, Any]:
    si = SystemInfoTool().execute().data or {}
    batt = si.get("battery") or {}
    batt_txt = f"{batt.get('percent')}% ({'charging' if batt.get('charging') else 'on battery'})" if batt.get("available") else "N/A"
    desktop = resolve_user_path("desktop")
    downloads = resolve_user_path("downloads")
    desk_count = len(list(desktop.iterdir())) if desktop.exists() else 0
    dl_count = len(list(downloads.iterdir())) if downloads.exists() else 0
    summary = (
        f"Daily Digest ({si.get('local_time', datetime.now().strftime('%Y-%m-%d %H:%M'))}): "
        f"{si.get('os', 'Windows')}, battery {batt_txt}, "
        f"active window: {si.get('active_window') or 'none'}, "
        f"Desktop has {desk_count} item(s), Downloads has {dl_count} item(s)."
    )
    return {"summary": summary, "system": si, "desktop_items": desk_count, "downloads_items": dl_count}


def _skill_file_organizer(path: str = "downloads", dry_run: bool = True, **_kwargs) -> Dict[str, Any]:
    target = resolve_user_path(path)
    if not target.exists() or not target.is_dir():
        raise ValueError(f"Directory not found: {target}")
    moves: List[Dict[str, str]] = []
    for item in sorted(target.iterdir()):
        if not item.is_file():
            continue
        cat = _categorize_ext(item.suffix)
        dest_dir = target / cat
        dest = dest_dir / item.name
        moves.append({"file": item.name, "category": cat, "dest": str(dest)})
        if not dry_run:
            dest_dir.mkdir(exist_ok=True)
            if not dest.exists():
                shutil.move(str(item), str(dest))
    return {"directory": str(target), "dry_run": bool(dry_run), "count": len(moves), "moves": moves[:50]}


def _skill_file_deduplicator(path: str = "downloads", max_files: int = 200, **_kwargs) -> Dict[str, Any]:
    target = resolve_user_path(path)
    if not target.exists() or not target.is_dir():
        raise ValueError(f"Directory not found: {target}")
    by_hash: Dict[str, List[str]] = {}
    scanned = 0
    for item in sorted(target.iterdir()):
        if not item.is_file():
            continue
        scanned += 1
        if scanned > max(1, min(int(max_files), 500)):
            break
        h = hashlib.sha256()
        with item.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        digest = h.hexdigest()
        by_hash.setdefault(digest, []).append(str(item))
    dupes = [{"sha256": d[:12], "files": paths} for d, paths in by_hash.items() if len(paths) > 1]
    return {"directory": str(target), "scanned": scanned, "duplicate_groups": dupes, "duplicate_group_count": len(dupes)}


def _skill_todo_from_notes(text: str = "", path: str = "", **_kwargs) -> Dict[str, Any]:
    raw = text
    if not raw and path:
        p = resolve_user_path(path)
        if not p.exists() or not p.is_file():
            raise ValueError(f"File not found: {p}")
        raw = p.read_text(encoding="utf-8", errors="replace")
    todos: List[str] = []
    pat = re.compile(r"^\s*(?:[-*]\s*\[\s\]\s*|TODO[:\s]+|FIXME[:\s]+|ACTION[:\s]+)(.+)$", re.I)
    for line in (raw or "").splitlines():
        m = pat.match(line)
        if m:
            todos.append(redact_sensitive_data(m.group(1).strip()))
    return {"count": len(todos), "todos": todos[:50]}


def _skill_compare_docs(path_a: str, path_b: str, max_lines: int = 80, **_kwargs) -> Dict[str, Any]:
    pa, pb = resolve_user_path(path_a), resolve_user_path(path_b)
    if not pa.is_file() or not pb.is_file():
        raise ValueError("Both path_a and path_b must point to existing files.")
    a_lines = pa.read_text(encoding="utf-8", errors="replace").splitlines()
    b_lines = pb.read_text(encoding="utf-8", errors="replace").splitlines()
    diff = list(difflib.unified_diff(a_lines, b_lines, fromfile=pa.name, tofile=pb.name, lineterm=""))
    capped = [redact_sensitive_data(line) for line in diff[: max(10, min(int(max_lines), 200))]]
    return {"identical": len(diff) == 0, "diff_lines": len(diff), "preview": capped}


def _skill_backup_files(path: str, backup_dir: str = "", **_kwargs) -> Dict[str, Any]:
    src = resolve_user_path(path)
    if not src.exists():
        raise ValueError(f"Source not found: {src}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest_root = resolve_user_path(backup_dir) if backup_dir else (src.parent / "backups")
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / f"{src.stem}-{stamp}{src.suffix}"
    if src.is_dir():
        shutil.copytree(src, dest)
    else:
        shutil.copy2(src, dest)
    return {"source": str(src), "backup": str(dest)}


def _skill_meeting_notes(text: str, **_kwargs) -> Dict[str, Any]:
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    actions = [redact_sensitive_data(l) for l in lines if re.search(r"\b(todo|action|follow\s+up|will|assign|deadline)\b", l, re.I)]
    decisions = [redact_sensitive_data(l) for l in lines if re.search(r"\b(decided|agreed|approved|confirmed)\b", l, re.I)]
    summary = redact_sensitive_data(" ".join(lines[:3]))[:300]
    return {"summary": summary, "decisions": decisions[:20], "action_items": actions[:20], "total_lines": len(lines)}


def _skill_email_draft(to: str = "", subject: str = "", key_points: str = "", **_kwargs) -> Dict[str, Any]:
    subj = subject.strip() or "Quick Follow-Up"
    points = [p.strip() for p in re.split(r"[;\n]+", key_points) if p.strip()]
    body_lines = [f"Hi {to.strip() or 'there'},", ""]
    if points:
        for p in points:
            body_lines.append(f"- {p}")
    else:
        body_lines.append("Just following up on our conversation.")
    body_lines.extend(["", "Best regards,"])
    return {"to": to.strip(), "subject": subj, "body": redact_sensitive_data("\n".join(body_lines))}


BUILTIN_SKILLS: Dict[str, SkillSpec] = {
    "daily-digest": SkillSpec("daily-digest", "Generate a concise daily PC & folder briefing.", (), ("digest", "system"), _skill_daily_digest),
    "file-organizer": SkillSpec("file-organizer", "Organize folder files by type (dry_run=True default).", ("path", "dry_run"), ("files", "automation"), _skill_file_organizer),
    "file-deduplicator": SkillSpec("file-deduplicator", "Find exact duplicate files by SHA-256 hash (read-only).", ("path",), ("files", "cleanup"), _skill_file_deduplicator),
    "todo-from-notes": SkillSpec("todo-from-notes", "Extract TODO/action items from raw text or a file.", ("text", "path"), ("notes", "productivity"), _skill_todo_from_notes),
    "compare-docs": SkillSpec("compare-docs", "Show a unified diff preview between two text files.", ("path_a", "path_b"), ("files", "diff"), _skill_compare_docs),
    "backup-files": SkillSpec("backup-files", "Create a timestamped backup copy of a file or folder.", ("path", "backup_dir"), ("files", "backup"), _skill_backup_files),
    "meeting-notes": SkillSpec("meeting-notes", "Structure raw notes into summary, decisions, and action items.", ("text",), ("notes", "summary"), _skill_meeting_notes),
    "email-draft": SkillSpec("email-draft", "Draft a clean email subject and body from key points.", ("to", "subject", "key_points"), ("email", "writing"), _skill_email_draft),
}


def get_catalog_xml() -> str:
    """OpenJarvis-style `<available_skills>` XML catalog for compact system-prompt injection."""
    lines = ["<available_skills>"]
    for spec in BUILTIN_SKILLS.values():
        lines.append(f'  <skill name="{spec.name}" params="{",".join(spec.params)}">{spec.description}</skill>')
    lines.append("</available_skills>")
    return "\n".join(lines)


def run_skill(name: str, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
    key = (name or "").strip().lower()
    if key not in BUILTIN_SKILLS:
        raise KeyError(f"Unknown skill '{name}'. Available: {sorted(BUILTIN_SKILLS.keys())}")
    return BUILTIN_SKILLS[key].runner(**(params or {}))


class SkillManagerTool(ToolInterface):
    """Discover and invoke OpenJarvis-style reusable skills."""

    @property
    def name(self) -> str:
        return "skill_manager"

    @property
    def description(self) -> str:
        return (
            "Discover or run reusable OpenJarvis-style skills: daily-digest, file-organizer, "
            "file-deduplicator, todo-from-notes, compare-docs, backup-files, meeting-notes, email-draft."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["list", "catalog_xml", "run"]},
                "skill": {"type": "string", "description": "Skill name when action is 'run'."},
                "params": {"type": "object", "description": "Arguments dictionary for the skill."},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        action = str(args.get("action", "")).strip().lower()
        if action not in ("list", "catalog_xml", "run"):
            return False
        if action == "run" and (not isinstance(args.get("skill"), str) or not args["skill"].strip()):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid skill_manager arguments.")
        action = str(kwargs["action"]).strip().lower()
        if action == "list":
            items = [
                {"name": s.name, "description": s.description, "params": list(s.params), "tags": list(s.tags)}
                for s in BUILTIN_SKILLS.values()
            ]
            return ToolResult(success=True, tool=self.name, data={"skills": items, "count": len(items)})
        if action == "catalog_xml":
            return ToolResult(success=True, tool=self.name, data={"xml": get_catalog_xml()})
        skill_name = str(kwargs["skill"]).strip().lower()
        try:
            out = run_skill(skill_name, kwargs.get("params") or {})
            return ToolResult(success=True, tool=self.name, data={"skill": skill_name, "result": out})
        except Exception as exc:
            logger.warning("skill_manager failed for %s: %s", skill_name, exc)
            return ToolResult(success=False, tool=self.name, error=str(exc))
