"""Safety policy and risk classification for desktop interaction and vision.

Ensures:
- LOW-RISK actions (mouse move, ordinary clicks, double clicks, scrolling,
  opening applications, switching windows, typing ordinary text) execute normally.
- HIGH-RISK actions (deleting files, sending messages/emails, submitting important forms,
  purchases, changing security/system settings, destructive commands) require explicit
  confirmation via ConfirmationManager.
- Redaction of sensitive screen data (passwords, tokens, API keys, payment info) so they
  are not stored, logged, or unnecessarily persisted.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple


# Pattern definitions for sensitive data redaction
_SENSITIVE_PATTERNS = [
    # API keys and tokens (Bearer, sk-, etc.)
    (re.compile(r"(?i)(?:bearer\s+|token[\s:=]+|api[_-]?key[\s:=]+|secret[\s:=]+)([a-zA-Z0-9_\-\.]{16,})"), r"[REDACTED_SECRET]"),
    # Credit Card Numbers (13 to 19 digits formatted or raw)
    (re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{15,16}\b"), "[REDACTED_PAYMENT_CARD]"),
    # Passwords in key-value format (password = ..., pwd: ...)
    (re.compile(r"(?i)(password|passwd|pwd)[\s:=]+(\S+)"), r"\1=[REDACTED_PASSWORD]"),
]

# High-risk target keyword regex patterns (case-insensitive)
_HIGH_RISK_TARGET_PATTERNS = [
    # Deleting / trashing / removing files or accounts
    re.compile(r"\b(delete|trash|remove\s+file|wipe|erase|destroy|drop\s+table|format\s+drive)\b", re.IGNORECASE),
    # Sending messages / emails / posts
    re.compile(r"\b(send\s+message|send\s+email|send\s+mail|submit\s+post|publish|broadcast)\b", re.IGNORECASE),
    # Submitting important forms (checkout, transfer, apply, finalize)
    re.compile(r"\b(submit\s+order|checkout|place\s+order|pay\s+now|transfer\s+funds|confirm\s+payment|make\s+payment)\b", re.IGNORECASE),
    # Purchases / buying
    re.compile(r"\b(purchase|buy\s+now|pay\s+\$|complete\s+purchase)\b", re.IGNORECASE),
    # Changing security or system settings
    re.compile(r"\b(change\s+password|reset\s+password|security\s+settings|disable\s+firewall|disable\s+antivirus|registry\s+editor|regedit|format\s+disk)\b", re.IGNORECASE),
]

# Sensitive query words that should trigger privacy protection
_SENSITIVE_QUERY_KEYWORDS = [
    "password", "passwd", "pin", "api key", "secret token",
    "credit card", "debit card", "cvv", "ssn", "social security"
]


def is_sensitive_vision_query(query: str) -> bool:
    """Check if the user is asking to extract or read sensitive credentials."""
    q_low = query.lower()
    return any(kw in q_low for kw in _SENSITIVE_QUERY_KEYWORDS)


def redact_sensitive_data(text: str) -> str:
    """Redact sensitive patterns (passwords, payment cards, tokens) from text before logging/storage."""
    if not isinstance(text, str) or not text:
        return text
    redacted = text
    for pattern, repl in _SENSITIVE_PATTERNS:
        redacted = pattern.sub(repl, redacted)
    return redacted


def sanitize_screen_text(text_list: list[str]) -> list[str]:
    """Sanitize lists of extracted text strings from OCR/vision."""
    return [redact_sensitive_data(t) for t in text_list]


def evaluate_action_risk(tool_name: str, args: Dict[str, Any]) -> Tuple[bool, Optional[str], Optional[str]]:
    """Evaluate whether an action is HIGH-risk requiring user confirmation.

    Returns:
        (is_high_risk: bool, reason: Optional[str], prompt: Optional[str])
    """
    if not isinstance(args, dict):
        return False, None, None

    # 1. Inspect visual click targets (click_element)
    if tool_name == "click_element":
        target = str(args.get("target", "")).strip()
        target_lower = target.lower()
        for pattern in _HIGH_RISK_TARGET_PATTERNS:
            if pattern.search(target_lower):
                desc = f"clicking '{target}'"
                prompt = f"I found the {target}. Should I click it?"
                return True, f"High-risk visual click on '{target}'", prompt

    # 2. Inspect direct mouse clicks with target descriptions if present
    elif tool_name == "mouse_click":
        target = str(args.get("target", "")).strip()
        if target:
            target_lower = target.lower()
            for pattern in _HIGH_RISK_TARGET_PATTERNS:
                if pattern.search(target_lower):
                    prompt = f"I found the {target}. Should I click it?"
                    return True, f"High-risk click on '{target}'", prompt

    # 3. Inspect keyboard typing for potentially destructive commands
    elif tool_name == "keyboard_type":
        text = str(args.get("text", "")).strip()
        text_lower = text.lower()
        # Destructive shell/system commands
        destructive_commands = [
            "rm -rf", "del /f", "del /s", "format c:", "drop database",
            "sudo rm", "rd /s /q", "rmdir /s /q"
        ]
        for cmd in destructive_commands:
            if cmd in text_lower:
                prompt = f"You are about to type a potentially destructive command '{text}'. Do you want to proceed?"
                return True, f"Potentially destructive command text '{text}'", prompt

    # 4. Closing application or window with unsaved / critical state
    elif tool_name in ("close_window", "close_application"):
        target = str(args.get("target", "")).strip().lower()
        if any(w in target for w in ("registry", "regedit", "format", "command prompt", "powershell", "terminal")):
            prompt = f"Closing {target} may terminate running system processes. Do you want to close it?"
            return True, f"Closing system window '{target}'", prompt

    # 5. Overwriting an existing local file requires explicit confirmation
    elif tool_name == "write_text_file":
        from pathlib import Path
        raw_path = str(args.get("path", "")).strip()
        if raw_path and Path(raw_path).expanduser().exists():
            prompt = f"The file '{raw_path}' already exists. Do you want me to overwrite it?"
            return True, f"Overwriting existing file '{raw_path}'", prompt

    return False, None, None
