"""General work-type auto-detector and prompt enhancer for JARVIS / TITAN."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class EnhancedPrompt:
    original: str
    work_type: str
    guidance: str
    context_note: str


_WORK_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "messaging",
        re.compile(r"\b(whatsapp|telegram|slack|discord|gmail|email|mail|message|msg|dm|reply|text\s+\w+)\b", re.I),
        "Verify the recipient/chat before sending; use confirmation before irreversible send actions.",
    ),
    (
        "vision_read",
        re.compile(r"\b(what(?:'s|\s+is)\s+on\s+(?:my\s+)?(?:\w+\s+)?screen|read\s+(?:what(?:'s|\s+is)\s+on|this|my|the)|explain\s+this|summarize\s+this|look\s+at|analyze\s+screen|see\s+on\s+screen)\b", re.I),
        "Use take_screenshot or read_browser_screen to answer accurately and suggest practical next steps.",
    ),
    (
        "rpa_workflow",
        re.compile(r"\b(workflow|automate|automation|sequence|routine|every\s+day|repeat|macro)\b", re.I),
        "Prefer automation_workflow to save, preview (dry_run), or execute multi-step sequences cleanly.",
    ),
    (
        "browser",
        re.compile(r"\b(chrome|edge|brave|firefox|browser|tab|url|website|webpage|youtube|google|github|reddit|search)\b", re.I),
        "Prefer browser_control / open_url / search_web / fetch_web_page or read_browser_screen as appropriate.",
    ),
    (
        "file_ops",
        re.compile(r"\b(file|folder|directory|downloads|documents|desktop|pdf|txt|csv|save|read|list\s+files|search\s+files|open\s+file)\b", re.I),
        "Prefer list_files, search_files, read_text_file, open_file, write_text_file, or open_folder tools.",
    ),
    (
        "media_system",
        re.compile(r"\b(volume|mute|unmute|louder|quieter|brightness|dim|play|pause|next\s+song|previous\s+song|music|battery|system\s+info|minimize|maximize|show\s+desktop)\b", re.I),
        "Prefer direct media_control, volume_control, brightness_control, window_control, or system_info tools.",
    ),
    (
        "app_launch",
        re.compile(r"\b(open|launch|start|switch\s+to|focus|close)\s+[a-z0-9]", re.I),
        "Prefer open_application, list_windows, focus_window, or close_window tools.",
    ),
    (
        "coding_research",
        re.compile(r"\b(code|bug|error|debug|pytest|test|python|javascript|typescript|react|api|explain|how\s+to|compare)\b", re.I),
        "Provide clear, accurate reasoning; fetch web docs if helpful and format code cleanly.",
    ),
)


def detect_work_type(text: str) -> tuple[str, str]:
    raw = (text or "").strip()
    if not raw:
        return "general_qa", "Answer helpfully and concisely."
    for work_type, pattern, guidance in _WORK_PATTERNS:
        if pattern.search(raw):
            return work_type, guidance
    return "general_qa", "Determine whether this is a question or an action request and handle it directly."


def enhance_user_prompt(raw_message: str) -> EnhancedPrompt:
    original = (raw_message or "").strip()
    work_type, guidance = detect_work_type(original)
    note = f"[Auto-detected work type: {work_type}] {guidance}"
    return EnhancedPrompt(original=original, work_type=work_type, guidance=guidance, context_note=note)
