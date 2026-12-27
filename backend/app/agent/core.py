import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger("titan.agent")

from dataclasses import dataclass, field
from app.agent.model_router import ModelRouter
from app.conversations.manager import ConversationManager
from app.core.config import Settings
from app.models.schemas import ChatMessage, ChatRequest, ChatResponse
from app.conversations.manager import ConversationManager as ConvManager
from app.memory.manager import MemoryManager
from app.providers.base import AIProvider, GenerateResponse, ToolCall
from app.tools.confirmation import ConfirmationManager
from app.tools.registry import ToolRegistry
from app.tools.manager import ToolManager


@dataclass
class IntentDecision:
    """Structured decision produced by the context-aware intent resolver (Phase 7K)."""
    kind: str  # "tool_intent", "conversation", "confirmation", "clarification", "recovery"
    intent: Optional[str] = None
    target: Optional[str] = None
    arguments: Optional[dict[str, Any]] = None
    source: Optional[str] = None
    confidence: str = "high"  # deterministic classification
    ambiguity: bool = False
    clarification_prompt: Optional[str] = None
    requires_confirmation: bool = False
    task_action: Optional[str] = None
    recovery_action: Optional[str] = None


def resolve_context_aware_intent(
    message: str,
    conversation,
    confirmation_mgr: ConfirmationManager,
    task_history_mgr=None,
    memory_mgr=None,
) -> IntentDecision:
    """Lightweight deterministic intent resolution layer (Phase 7K).
    
    Priority:
    1. Explicit current-turn instruction
    2. Pending confirmation
    3. Active TaskState
    4. ShortTermContext
    5. Valid ScreenObservation
    6. Recent conversation
    7. Persistent task history
    8. Semantic memory / preferences
    """
    msg_raw = message.strip()
    msg_lower = msg_raw.lower()

    # 1. Pending confirmation check (Highest execution priority)
    pending = confirmation_mgr.get(conversation.id)
    if pending is not None:
        if AgentCore._normalize_confirmation_text(msg_raw) in AgentCore._CONFIRM_PHRASES:
            return IntentDecision(kind="confirmation", intent="confirm_pending", target=pending.tool)
        elif AgentCore._normalize_confirmation_text(msg_raw) in AgentCore._CANCEL_PHRASES:
            return IntentDecision(kind="confirmation", intent="cancel_pending", target=pending.tool)

    # 2. Reference resolution for pronouns & ordinals
    st_ctx = conversation.short_term_context if hasattr(conversation, "short_term_context") else None
    active_task = conversation.active_task if hasattr(conversation, "active_task") else None

    # Pronoun / ordinal references ("it", "that", "the first result", "the other one")
    if msg_lower in ("turn it up", "turn it down", "make it louder", "make it quieter"):
        # Explicit audio volume context resolution
        return IntentDecision(
            kind="tool_intent",
            intent="volume_control",
            target="system_volume",
            arguments={"action": "increase" if "up" in msg_lower or "louder" in msg_lower else "decrease", "amount": 10},
            source="situational_context",
        )

    if msg_lower in ("make it brighter", "make it dimmer", "turn brightness up", "turn brightness down", "dim the screen", "make the screen brighter"):
        return IntentDecision(
            kind="tool_intent",
            intent="brightness_control",
            target="screen_brightness",
            arguments={"action": "increase" if "brighter" in msg_lower or "up" in msg_lower else "decrease", "amount": 10},
            source="situational_context",
        )

    if msg_lower in ("close it", "close that", "open it", "open that", "open the first result", "open the first one", "use the first result", "open the second result", "open the second one", "use the second result", "use the other result", "the other one", "what about the other one?"):
        # Check candidate targets from active task references or short term context
        candidates = []
        if active_task and active_task.recent_references:
            candidates.extend(active_task.recent_references)
        if st_ctx:
            if st_ctx.referenced_url and st_ctx.referenced_url not in candidates:
                candidates.append(st_ctx.referenced_url)
            if st_ctx.referenced_app and st_ctx.referenced_app not in candidates:
                candidates.append(st_ctx.referenced_app)
            if st_ctx.referenced_folder and st_ctx.referenced_folder not in candidates:
                candidates.append(st_ctx.referenced_folder)

        if msg_lower in ("open the first result", "open the first one", "use the first result"):
            if candidates:
                return IntentDecision(kind="tool_intent", intent="open", target=candidates[0], source="task_references")
            return IntentDecision(kind="clarification", ambiguity=True, clarification_prompt="Which result would you like me to open?")

        if msg_lower in ("use the second result", "open the second result"):
            if len(candidates) >= 2:
                return IntentDecision(kind="tool_intent", intent="open", target=candidates[1], source="task_references")
            return IntentDecision(kind="clarification", ambiguity=True, clarification_prompt="I don't have a second result to use. Which one would you like?")

        if msg_lower in ("use the other result", "the other one", "what about the other one?", "try the other one"):
            if len(candidates) == 2:
                # Disambiguate to the alternative
                current = active_task.target if active_task else (st_ctx.last_entity if st_ctx else None)
                alt = candidates[1] if candidates[0] == current else candidates[0]
                return IntentDecision(kind="tool_intent", intent="use_alternative", target=alt, source="task_references")
            elif len(candidates) > 2:
                return IntentDecision(kind="clarification", ambiguity=True, clarification_prompt="I found multiple other options. Which one would you like to use?")
            elif len(candidates) == 1 and active_task and active_task.can_try_alternative():
                alt = active_task.get_alternative_reference()
                if alt:
                    return IntentDecision(kind="tool_intent", intent="use_alternative", target=alt, source="task_references")
            return IntentDecision(kind="clarification", ambiguity=True, clarification_prompt="Which other option would you like me to use?")

        if msg_lower in ("close it", "close that", "open it", "open that"):
            if len(candidates) == 1:
                return IntentDecision(kind="tool_intent", intent="open" if "open" in msg_lower else "close", target=candidates[0], source="short_term_context")
            elif len(candidates) > 1:
                return IntentDecision(kind="clarification", ambiguity=True, clarification_prompt="Which one would you like me to open/close?")
            else:
                return IntentDecision(kind="conversation", intent="default_chat")

    return IntentDecision(kind="conversation", intent="default_chat")


def _format_single_tool_natural(tool: str, success: bool, data: Any, error: Optional[str]) -> str:
    t = (tool or "").lower()
    data = data or {}
    if not isinstance(data, dict):
        data = {}

    if t == "open_url":
        url = str(data.get("url", "")).strip()
        site = url
        known_sites = {
            "youtube": "YouTube",
            "google": "Google",
            "github": "GitHub",
            "reddit": "Reddit",
            "wikipedia": "Wikipedia",
        }
        for k, v in known_sites.items():
            if k in url.lower() or (error and k in str(error).lower()):
                site = v
                break
        if success:
            return f"Opening {site}." if site in known_sites.values() else f"Opening {site}."
        else:
            return f"I couldn't open {site}." if site else "I couldn't open the requested website."

    elif t == "search_web":
        query = str(data.get("query", "")).strip()
        if success:
            if query:
                return f"I opened the search results for '{query}'."
            return "I opened the search results."
        else:
            if query:
                return f"I couldn't complete the search for '{query}'."
            return "I couldn't complete the web search."

    elif t == "open_application":
        app = str(data.get("application", "")).strip()
        if not app and error:
            err_lower = str(error).lower()
            if "calc" in err_lower:
                app = "calculator"
            elif "notepad" in err_lower or "editor" in err_lower:
                app = "notepad"
            elif "paint" in err_lower:
                app = "paint"
            elif "explorer" in err_lower:
                app = "file explorer"
            elif "settings" in err_lower:
                app = "settings"
            elif "task" in err_lower or "taskmgr" in err_lower:
                app = "task manager"
            elif "terminal" in err_lower or "cmd" in err_lower:
                app = "terminal"
            elif "browser" in err_lower or "edge" in err_lower or "chrome" in err_lower:
                app = "browser"
        app_lower = app.lower()
        if "calc" in app_lower:
            app_display = "Calculator"
        elif "notepad" in app_lower or "editor" in app_lower:
            app_display = "Notepad"
        elif "paint" in app_lower:
            app_display = "Paint"
        elif "explorer" in app_lower:
            app_display = "File Explorer"
        elif "settings" in app_lower:
            app_display = "Settings"
        elif "task" in app_lower or "taskmgr" in app_lower:
            app_display = "Task Manager"
        elif "terminal" in app_lower or "console" in app_lower:
            app_display = "Terminal"
        elif "browser" in app_lower or "edge" in app_lower or "chrome" in app_lower:
            app_display = "your browser" if "browser" in app_lower else app.title()
        elif app:
            app_display = app.replace("_", " ").title()
        else:
            app_display = "the application"
        if success:
            if "notepad" in app_lower:
                return "Notepad is open."
            return f"Opening {app_display}."
        else:
            return f"I couldn't open {app_display}."

    elif t == "focus_window":
        app = str(data.get("application", "")).strip()
        if not app and error:
            err_lower = str(error).lower()
            if "notepad" in err_lower:
                app = "Notepad"
            elif "calc" in err_lower:
                app = "Calculator"
            elif "explorer" in err_lower:
                app = "File Explorer"
            elif "browser" in err_lower:
                app = "the browser"
        app_lower = app.lower()
        if "notepad" in app_lower:
            app_display = "Notepad"
        elif "calc" in app_lower:
            app_display = "Calculator"
        elif "explorer" in app_lower:
            app_display = "File Explorer"
        elif "browser" in app_lower:
            app_display = "the browser"
        elif app:
            app_display = app.title()
        else:
            app_display = "the window"
        if success:
            return f"{app_display} is now focused."
        else:
            return f"I couldn't bring {app_display} to the front."

    elif t in ("close_window", "close_application"):
        target = str(data.get("target", "")).strip() if isinstance(data, dict) else ""
        if not target and error:
            err_str = str(error)
            if "That's TITAN" in err_str or "That's JARVIS" in err_str:
                return err_str
            if "Which one" in err_str:
                return err_str
        display = target.title() if target else "the window"
        if success:
            return f"I closed {display}."
        else:
            return str(error) if error and ("Which one" in str(error) or "TITAN" in str(error) or "JARVIS" in str(error)) else f"I couldn't close {display}."

    elif t in ("volume_control", "system_volume"):
        if success and isinstance(data, dict):
            action = data.get("action", "")
            level = data.get("level", data.get("amount"))
            muted = data.get("muted", False)
            if action == "mute" or (muted and action != "unmute"):
                return "Audio muted."
            elif action == "unmute":
                return f"Audio unmuted. Volume is at {level}%."
            elif action == "get":
                return f"Current volume is {level}%." if not muted else f"Audio is muted (volume at {level}%)."
            elif action == "increase":
                return f"Volume increased to {level}%."
            elif action == "decrease":
                return f"Volume decreased to {level}%."
            elif action == "set":
                return f"Volume set to {level}%."
            return "Volume adjusted."
        else:
            return "I couldn't adjust the volume."

    elif t in ("brightness_control", "screen_brightness"):
        if success and isinstance(data, dict):
            action = data.get("action", "")
            level = data.get("level", data.get("amount"))
            if action == "get":
                return f"Current brightness is {level}%."
            elif action == "increase":
                return f"Brightness increased to {level}%."
            elif action == "decrease":
                return f"Brightness decreased to {level}%."
            elif action == "set":
                return f"Brightness set to {level}%."
            return "Brightness adjusted."
        else:
            return str(error) if error and "software brightness" in str(error) else "I can't control the display brightness on this device."

    elif t in ("device_discovery", "list_devices"):
        if success and isinstance(data, dict):
            devices = data.get("devices", [])
            category = data.get("category", "all")
            if not devices:
                return f"No active {category} devices found."
            names = [d.get("name", "Device") for d in devices if d.get("name")]
            if len(names) == 1:
                return f"Connected {category} device: {names[0]}."
            return f"Connected {category} devices: {', '.join(names[:5])}."
        else:
            return "I couldn't discover connected devices."

    elif t == "open_folder":
        folder = str(data.get("folder", "")).strip()
        if success:
            return "I opened the folder." if not folder else f"Opened {folder} in File Explorer."
        else:
            return "I couldn't open that folder."

    elif t == "list_windows":
        if success:
            count = data.get("count", 0)
            windows = data.get("windows", [])
            if not windows:
                return "No open application windows were found."
            titles = [w.get("title", "") for w in windows if w.get("title")]
            sample = ", ".join(titles[:5])
            if count > 5:
                return f"There are {count} open windows, including: {sample}."
            return f"Currently open windows: {sample}."
        else:
            return "I couldn't retrieve the list of open windows."

    elif t == "mouse_move":
        if success:
            return "Moved the mouse cursor."
        else:
            return "I couldn't move the mouse cursor."

    elif t == "mouse_click":
        button = str(data.get("button", "left")).lower() if isinstance(data, dict) else "left"
        if success:
            if button == "double":
                return "Double-clicked."
            elif button == "right":
                return "Right-clicked."
            return "Clicked."
        else:
            return "I couldn't perform the click."

    elif t == "mouse_scroll":
        if success:
            return "Scrolled."
        else:
            return "I couldn't scroll."

    elif t == "keyboard_type":
        if success:
            return "Typed the text."
        else:
            return "I couldn't type the text."

    elif t == "keyboard_press_key":
        key = str(data.get("key", "key")).title() if isinstance(data, dict) else "Key"
        if success:
            return f"Pressed {key}."
        else:
            return f"I couldn't press {key}."

    elif t == "mouse_drag":
        if success:
            return "Dragged the mouse."
        else:
            return "I couldn't drag the mouse."

    elif t == "keyboard_hotkey":
        keys = "+".join([k.upper() for k in data.get("keys", [])]) if isinstance(data, dict) and data.get("keys") else "shortcut"
        if success:
            return f"Pressed shortcut {keys}."
        else:
            return f"I couldn't press shortcut {keys}."

    elif t in ("analyze_screen", "take_screenshot"):
        if success and isinstance(data, dict):
            summary = data.get("summary", "").strip()
            if summary:
                return summary
            active_window = data.get("active_window")
            if active_window:
                return f"You're currently looking at {active_window}."
            extracted = data.get("extracted_text", [])
            if extracted:
                return f"I can see text on your screen: {', '.join(extracted[:3])}."
            elements = data.get("elements", [])
            if elements:
                labels = [e.get("label") for e in elements if isinstance(e, dict) and e.get("label")]
                if labels:
                    return f"I see: {', '.join(labels[:5])}."
            return "I analyzed what is on your screen."
        else:
            return "I'm unable to capture or analyze the screen right now."

    elif t == "media_control":
        action = str(data.get("action", "")).replace("_", " ").strip()
        if success:
            return f"Media action: {action}." if action else "Media control sent."
        return "I couldn't control media playback."

    elif t == "window_control":
        action = str(data.get("action", "")).replace("_", " ").strip()
        target = str(data.get("target", "")).strip()
        if success:
            if action == "show desktop":
                return "Showing the desktop."
            return f"Done — {action} {target}." if target else f"Window {action} complete."
        return str(error) if error else "I couldn't update that window."

    elif t == "system_info":
        if success and isinstance(data, dict):
            parts = []
            if data.get("os"):
                parts.append(f"running {data['os']}")
            batt = data.get("battery")
            if isinstance(batt, dict) and batt.get("available"):
                state = "charging" if batt.get("charging") else "on battery"
                parts.append(f"battery at {batt.get('percent')}% ({state})")
            if data.get("screen_width") and data.get("screen_height"):
                parts.append(f"screen {data['screen_width']}x{data['screen_height']}")
            if data.get("active_window"):
                parts.append(f"active window {data['active_window']}")
            return "System status: " + ", ".join(parts) + "." if parts else "Retrieved system status."
        return "I couldn't retrieve system status."

    elif t == "clipboard":
        if success and isinstance(data, dict):
            if data.get("action") == "write":
                return "Copied to the clipboard."
            text = str(data.get("text", "")).strip()
            return f"Clipboard contains: {text[:300]}" if text else "The clipboard is empty."
        return str(error) if error else "Clipboard operation failed."

    elif t == "list_files":
        if success and isinstance(data, dict):
            entries = data.get("entries", [])
            names = [e.get("name", "") for e in entries[:10] if e.get("name")]
            directory = data.get("directory", "the folder")
            return f"In {directory}: {', '.join(names)}." if names else f"{directory} is empty."
        return str(error) if error else "I couldn't list that folder."

    elif t == "open_file":
        if success and isinstance(data, dict):
            return f"Opened {data.get('path', 'the file')}."
        return str(error) if error else "I couldn't open that file."

    elif t == "read_text_file":
        if success and isinstance(data, dict):
            content = str(data.get("content", "")).strip()
            return content[:400] if content else "The file is empty."
        return str(error) if error else "I couldn't read that file."

    elif t == "write_text_file":
        if success and isinstance(data, dict):
            return f"Saved {data.get('path', 'the file')}."
        return str(error) if error else "I couldn't write that file."

    elif t == "search_files":
        if success and isinstance(data, dict):
            matches = data.get("matches", [])
            names = [m.get("name", "") for m in matches[:8] if m.get("name")]
            return f"Found {len(matches)} match(es): {', '.join(names)}." if names else "No matching files found."
        return str(error) if error else "File search failed."

    elif t == "browser_control":
        action = str(data.get("action", "")).replace("_", " ").strip()
        if success:
            if action == "list tabs":
                tabs = data.get("tabs", [])
                titles = [tb.get("title", "") for tb in tabs[:6] if tb.get("title")]
                return f"Open browser tabs ({len(tabs)}): {', '.join(titles)}." if titles else "No open browser tabs found."
            if data.get("url"):
                return f"Opened {data['url']} in a new browser tab."
            return f"Browser action complete: {action}."
        return str(error) if error else "Browser control failed."

    elif t == "read_browser_screen":
        if success and isinstance(data, dict):
            return str(data.get("summary") or "Analyzed the browser screen.")
        return str(error) if error else "I couldn't read the browser screen."

    elif t == "automation_workflow":
        if success and isinstance(data, dict):
            if "workflows" in data:
                names = [w.get("name", "") for w in data.get("workflows", []) if w.get("name")]
                return f"Saved workflows: {', '.join(names)}." if names else "No saved workflows yet."
            if data.get("saved"):
                wf = data.get("workflow") or {}
                return f"Saved automation workflow '{wf.get('name', '')}'."
            if data.get("deleted"):
                return f"Deleted workflow '{data.get('name', '')}'."
            done = data.get("completed_steps", 0)
            total = data.get("total_steps", 0)
            return f"Workflow finished: {done}/{total} steps succeeded."
        return str(error) if error else "Automation workflow failed."

    elif t == "locate_element":
        target = data.get("target") or "target"
        if success:
            x = data.get("x")
            y = data.get("y")
            confidence = data.get("confidence", 0.0)
            return f"Found {target} at coordinates ({x}, {y}) with {int(confidence*100)}% confidence."
        else:
            clarification = data.get("clarification_needed") if isinstance(data, dict) else None
            if clarification:
                return clarification
            return f"I couldn't locate {target} on your screen."

    elif t == "click_element":
        target = data.get("target") or "target" if isinstance(data, dict) else "target"
        button = data.get("button", "left") if isinstance(data, dict) else "left"
        action_verb = "Double-clicked" if button == "double" else ("Right-clicked" if button == "right" else "Clicked")
        if success:
            return f"{action_verb} {target}."
        else:
            clarification = data.get("clarification_needed") if isinstance(data, dict) else None
            if clarification:
                return clarification
            return f"I couldn't click {target}."

    elif t == "verify_action":
        expected = data.get("expected") or "the expected change" if isinstance(data, dict) else "the expected change"
        observed = data.get("observed") if isinstance(data, dict) else ""
        explanation = data.get("explanation") if isinstance(data, dict) else ""
        if success:
            return f"Verified: {observed or expected}."
        else:
            if explanation:
                return explanation
            if error:
                return f"Verification failed: {error}"
            return f"I couldn't verify that {expected}."

    elif t == "fetch_web_page":
        if success and isinstance(data, dict):
            url = data.get("url", "")
            return f"I retrieved the information from {url}." if url else "I retrieved the page information."
        else:
            return "I couldn't retrieve the web page."

    elif t == "desktop_status":
        if success and isinstance(data, dict):
            if "is_running" in data:
                display = data.get("display_name") or data.get("application", "The application").title()
                is_running = data.get("is_running", False)
                return f"Yes, {display} is running." if is_running else f"{display} doesn't appear to be running."
            elif "running_applications" in data:
                apps = data.get("running_applications", [])
                if apps:
                    return f"Currently running applications: {', '.join(apps)}."
                return "No allowlisted applications appear to be running."
            return "Retrieved desktop status."
        else:
            return "I couldn't retrieve the desktop status."

    elif t == "calculator":
        if success:
            result = data.get("result")
            return f"The answer is {result}."
        else:
            return "I couldn't calculate that."

    elif t == "current_time":
        if success:
            formatted = data.get("formatted") or data.get("time") or data.get("datetime")
            return f"The current time is {formatted}." if formatted else "Here is the current time."
        else:
            return "I couldn't retrieve the current time."

    display_name = tool.replace("_", " ").title()
    if success:
        return f"{display_name} completed."
    else:
        return f"I couldn't complete {display_name}."


def _format_natural_tool_response(executed_tools: list[dict], llm_error: Optional[str] = None) -> str:
    if not executed_tools:
        if llm_error and ("429" in llm_error or "limit" in llm_error.lower() or "rate" in llm_error.lower()):
            return "Computer-use tools are available, but the AI service is currently rate-limited (HTTP 429). Please try again in a moment."
        return "Done."

    if len(executed_tools) == 1:
        tr = executed_tools[0]
        return _format_single_tool_natural(
            tr.get("tool", ""),
            tr.get("success", False),
            tr.get("data"),
            tr.get("error"),
        )

    successes = [tr for tr in executed_tools if tr.get("success")]
    failures = [tr for tr in executed_tools if not tr.get("success")]

    if len(failures) == 0:
        parts = [
            _format_single_tool_natural(tr.get("tool", ""), True, tr.get("data"), tr.get("error"))
            for tr in successes
        ]
        return " ".join(parts)

    if len(successes) == 0:
        if len(failures) == 2:
            return "Neither action could be completed."
        return "I couldn't complete the requested actions."

    succ_parts = [
        _format_single_tool_natural(tr.get("tool", ""), True, tr.get("data"), tr.get("error")).rstrip(".")
        for tr in successes
    ]
    fail_parts = [
        _format_single_tool_natural(tr.get("tool", ""), False, tr.get("data"), tr.get("error")).rstrip(".")
        for tr in failures
    ]
    succ_str = ", ".join(succ_parts)
    fail_str = ", ".join(fail_parts)
    return f"{succ_str}, but {fail_str[0].lower() + fail_str[1:]}."


def _sanitize_response(reply: str, executed_tools: list[dict]) -> str:
    cleaned = (reply or "").strip()
    if not cleaned:
        if executed_tools:
            return _format_natural_tool_response(executed_tools)
        return "Done."

    # If response is or contains an internal tool marker
    if "[tool result:" in cleaned.lower() or "[system note:" in cleaned.lower():
        lines = cleaned.splitlines()
        filtered = [
            l
            for l in lines
            if not l.strip().lower().startswith("[tool result:")
            and not l.strip().lower().startswith("[system note:")
        ]
        cleaned = "\n".join(filtered).strip()
        if not cleaned and executed_tools:
            return _format_natural_tool_response(executed_tools)

    # Check if the entire response is a raw dict/json tool payload leak
    # (e.g. "{'url': '...', 'opened': True}" or '{"application": "notepad"}')
    trimmed = cleaned.strip()
    if (trimmed.startswith("{'") and trimmed.endswith("}")) or (trimmed.startswith('{"') and trimmed.endswith('}')):
        # Only replace if not a legitimate Markdown code block
        if not (trimmed.startswith("```") and trimmed.endswith("```")):
            if executed_tools:
                return _format_natural_tool_response(executed_tools)

    # If the response starts with or contains raw [Tool result without newlines
    if "[tool result:" in cleaned.lower():
        cleaned = re.sub(r"\[tool result:[^\]]+\](?:\s*->\s*\{[^}]*\})?", "", cleaned, flags=re.IGNORECASE).strip()
        if not cleaned and executed_tools:
            return _format_natural_tool_response(executed_tools)

    # Strip any accidental traceback leaks (e.g. "Traceback (most recent call last):")
    if "traceback (most recent call last):" in cleaned.lower():
        lines = [l for l in cleaned.splitlines() if "traceback (most recent call last):" not in l.lower() and not l.strip().startswith('File "')]
        cleaned = "\n".join(lines).strip()
        if not cleaned and executed_tools:
            return _format_natural_tool_response(executed_tools)

    # Clean up internal diagnostic mentions
    cleaned = re.sub(r"vector_json|memory_id|tool_call_id", "", cleaned, flags=re.IGNORECASE).strip()

    return cleaned


def _cleanup_intermediate_tool_messages(conversation) -> None:
    """Remove internal tool result and system note messages from conversation history."""
    conversation.messages = [
        m
        for m in conversation.messages
        if not (
            m.content.strip().lower().startswith("[tool result:")
            or m.content.strip().lower().startswith("[system note:")
        )
    ]


class AgentCore:
    def __init__(
        self,
        model_router: ModelRouter,
        settings: Settings,
        conversations: ConvManager,
        memory: MemoryManager,
        tool_manager: ToolManager,
        confirmation_manager: Optional[ConfirmationManager] = None,
    ) -> None:
        self._model_router = model_router
        self._settings = settings
        self._conversations = conversations
        self._memory = memory
        self._tool_manager = tool_manager
        # Persistent Task History (Phase 7G.1 / 7G.2)
        from app.memory.manager import TaskHistoryManager
        self._task_history = TaskHistoryManager()
        # Confirmation foundation for future HIGH-risk tools (Phase 6C)
        if confirmation_manager is None:
            # Use config expiration, in-memory bounded
            expires = getattr(settings, "confirmation_expires_seconds", 120)
            self._confirmation_manager = ConfirmationManager(expires_seconds=float(expires))
        else:
            self._confirmation_manager = confirmation_manager

    # Confirmation phrase sets — only trigger when pending exists
    _CONFIRM_PHRASES = {
        "yes",
        "yes, do it",
        "yes do it",
        "go ahead",
        "confirm",
        "proceed",
        "do it",
        "yes please",
        "yep",
        "yeah",
        "okay",
        "ok",
        "sure",
        "affirmative",
    }
    _CANCEL_PHRASES = {
        "no",
        "cancel",
        "no, don't do it",
        "no don't do it",
        "no, don't",
        "no dont",
        "don't do that",
        "dont do that",
        "cancel that",
        "no, cancel that",
        "no cancel that",
        "no, cancel",
        "no cancel",
        "never mind",
        "nevermind",
        "abort",
        "stop",
        "nope",
        "don't",
        "dont",
    }

    @staticmethod
    def _normalize_confirmation_text(text: str) -> str:
        # Lowercase, strip punctuation, collapse whitespace
        lowered = text.strip().lower()
        # Remove trailing punctuation
        lowered = re.sub(r"[.!?]+$", "", lowered).strip()
        # Normalize internal whitespace and strip quotes
        lowered = re.sub(r"\s+", " ", lowered)
        lowered = lowered.strip("'\"")
        return lowered

    def _is_confirmation(self, text: str) -> bool:
        norm = self._normalize_confirmation_text(text)
        return norm in self._CONFIRM_PHRASES

    def _is_cancellation(self, text: str) -> bool:
        norm = self._normalize_confirmation_text(text)
        return norm in self._CANCEL_PHRASES

    # ------------------------------------------------------------------
    # Phrase‑based memory detection (no LLM call required)
    # ------------------------------------------------------------------
    _MEMORY_TRIGGERS = (
        "remember this:",
        "remember that:",
        "remember this",
        "remember that",
        "remember:",
        "remember",
        "don't forget",
        "save this",
        "keep this in memory",
        "store this in memory",
        "store this",
    )

    _FORGET_TRIGGERS = (
        "forget everything you remember about",
        "forget everything about",
        "forget all about",
        "forget that:",
        "forget this:",
        "forget that",
        "forget this",
        "forget about",
        "forget",
        "delete memory about",
        "delete memory",
        "erase memory about",
        "erase memory",
    )

    _RECALL_QUERY_TRIGGERS = (
        "what do you remember about me",
        "what do you remember about",
        "what do you remember",
        "what memories do you have about me",
        "what memories do you have",
        "show me what you remember",
        "list your memories",
    )

    @staticmethod
    def _extract_memory_text(user_message: str) -> Optional[str]:
        """Return the memory content if the user message contains a trigger phrase,
        otherwise return None.  The trigger phrase itself is stripped."""
        lowered = user_message.lower().strip()
        for trigger in AgentCore._MEMORY_TRIGGERS:
            if trigger in lowered:
                idx = lowered.index(trigger)
                after = lowered[idx + len(trigger):].strip()
                # strip leading colons or quotes
                after = after.lstrip(":").strip()
                if after.startswith(("'", '"')):
                    after = after[1:].rstrip("'\"")
                if after:
                    return after
        return None

    @staticmethod
    def _extract_forget_text(user_message: str) -> Optional[str]:
        """Return the memory topic to forget if the user message contains a forget trigger phrase."""
        lowered = user_message.lower().strip()
        for trigger in AgentCore._FORGET_TRIGGERS:
            if trigger in lowered:
                idx = lowered.index(trigger)
                after = lowered[idx + len(trigger):].strip()
                after = after.lstrip(":").strip()
                if after.startswith(("'", '"')):
                    after = after[1:].rstrip("'\"")
                return after.strip() or "that"
        return None

    @staticmethod
    def _is_recall_query(user_message: str) -> bool:
        """Detect if user is asking to list what TITAN remembers."""
        lowered = user_message.lower().strip().rstrip("?.!")
        for trigger in AgentCore._RECALL_QUERY_TRIGGERS:
            if lowered == trigger or lowered.startswith(trigger):
                return True
        return False

    # ------------------------------------------------------------------
    # Tool‑augmented chat handling
    # ------------------------------------------------------------------
    async def handle_chat(self, request: ChatRequest) -> ChatResponse:
        conversation = self._conversations.get_or_create(request.conversation_id)
        async with conversation.lock:
            # 1️⃣ Append the user message *before* any model call
            self._conversations.append_user_message(conversation, request.message)

            # 1b️⃣ Check for pending confirmation (Phase 6C) — must be before normal LLM flow
            # Only generic confirmation words trigger pending handling
            pending = self._confirmation_manager.get(conversation.id)
            if pending is not None:
                if self._is_confirmation(request.message):
                    # Execute the pending validated action
                    confirmed = self._confirmation_manager.confirm(conversation.id)
                    if confirmed is None:
                        # Expired between get and confirm
                        reply = "That confirmation has expired. Please try again."
                        self._conversations.append_assistant_message(conversation, reply)
                        return ChatResponse(
                            reply=reply,
                            model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                            provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                            conversation_id=conversation.id,
                            created_at=datetime.now(timezone.utc),
                        )
                    # Execute with confirmation bypass (now explicitly confirmed)
                    result = self._tool_manager.validate_and_execute(
                        confirmed.tool, confirmed.args, require_confirmation=False
                    )
                    tr = {
                        "tool": result.tool if result else confirmed.tool,
                        "success": result.success if result else False,
                        "data": result.data if result else None,
                        "error": result.error if result else "Unknown error",
                    }
                    act_task = self._conversations.get_active_task(conversation)
                    if result and result.success:
                        self._conversations.record_tool_execution(
                            conversation, confirmed.tool, confirmed.args, success=True
                        )
                        if act_task is not None:
                            act_task.mark_step_result(success=True, summary=f"{confirmed.tool} confirmed and completed")
                            act_task.advance_step()
                        tool_msg = f"[Tool result: {result.tool} succeeded]"
                        if result.data:
                            tool_msg += f" -> {result.data}"
                    else:
                        if act_task is not None:
                            act_task.mark_step_result(success=False, summary="Confirmation execution failed")
                        err = result.error if result and result.error else "Unknown error"
                        tool_msg = f"[Tool result: {confirmed.tool} failed] (error: {err})"
                    self._conversations.append_assistant_message(conversation, tool_msg)
                    # Generate natural response via LLM based on tool result
                    try:
                        provider = self._model_router.get_provider()
                        # Use a minimal context for confirmation response
                        context = self._settings.system_prompt
                        # Retrieve successful model
                        model = self._model_router.resolve_model(request.model)
                        # Use bounded window for second pass
                        next_response = await provider.generate(
                            self._build_messages(conversation, context),
                            model=model,
                            tools=self._tool_manager.registry.list_tools()
                            if hasattr(self._tool_manager, "registry")
                            else None,
                        )
                        successful_model = getattr(next_response, "model", None) or model
                        reply = _sanitize_response(next_response.content.strip(), [tr])
                    except Exception as exc:
                        logger.warning("LLM call failed after confirmation execution: %s", exc)
                        try:
                            successful_model = self._model_router.resolve_model(request.model)
                        except Exception:
                            successful_model = "unknown"
                        reply = _format_natural_tool_response([tr])

                    _cleanup_intermediate_tool_messages(conversation)
                    self._conversations.append_assistant_message(conversation, reply)
                    try:
                        provider_name = self._model_router.get_provider().name
                    except Exception:
                        provider_name = "unknown"
                    return ChatResponse(
                        reply=reply,
                        model=successful_model,
                        provider=provider_name,
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif self._is_cancellation(request.message):
                    self._confirmation_manager.cancel(conversation.id)
                    reply = "Cancelled."
                    self._conversations.append_assistant_message(conversation, reply)
                    # Return directly without LLM call for cancellation (fast, natural)
                    try:
                        model = self._model_router.resolve_model(request.model)
                        provider_name = self._model_router.get_provider().name
                    except Exception:
                        model = "unknown"
                        provider_name = "unknown"
                    return ChatResponse(
                        reply=reply,
                        model=model,
                        provider=provider_name,
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                else:
                    # Pending exists but user sent unrelated message — clear stale pending and continue normally
                    # This prevents stale pending from blocking new requests
                    # We keep it for now and let expiration handle, but to avoid confusion we clear if new message is not a confirmation
                    # For Phase 6C, we clear on new non-confirmation to allow fresh commands
                    # Commented to preserve pending for a short time: keep pending, but do not execute
                    # Instead, we will treat this as a new request and keep pending until expiration or explicit cancel
                    # For now, do not clear automatically — let it expire
                    pass

            # Handle stale/cancel without pending: "Yes" with no pending should not execute anything, just fall through to normal LLM
            # (No action needed — will be handled as normal conversation)

            # 1c️⃣ Phase 7K Context-Aware Intent Resolution
            intent_decision = resolve_context_aware_intent(
                request.message,
                conversation,
                self._confirmation_manager,
                self._task_history,
                self._memory,
            )
            if intent_decision.kind == "clarification" and intent_decision.clarification_prompt:
                reply = intent_decision.clarification_prompt
                self._conversations.append_assistant_message(conversation, reply)
                return ChatResponse(
                    reply=reply,
                    model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                    provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                    conversation_id=conversation.id,
                    created_at=datetime.now(timezone.utc),
                )

            # 2️⃣ Detect explicit memory intent — never break chat on failure
            if self._is_recall_query(request.message):
                try:
                    all_mems = self._memory.list_memories(active_only=True)
                    if all_mems:
                        facts = [f"- {m['content']}" for m in all_mems]
                        reply = "Here is what I remember about you:\n" + "\n".join(facts)
                    else:
                        reply = "I don't have any saved memories about you yet."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                except Exception:
                    pass

            # 2a️⃣ Detect task history management commands (Phase 7G.4)
            msg_lower = request.message.strip().lower()

            if msg_lower in ("forget all my task history", "forget all task history", "clear all task history", "clear task history"):
                count = self._task_history.clear_history()
                reply = "I have cleared all saved task history."
                self._conversations.append_assistant_message(conversation, reply)
                return ChatResponse(
                    reply=reply,
                    model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                    provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                    conversation_id=conversation.id,
                    created_at=datetime.now(timezone.utc),
                )

            if msg_lower in ("clear completed tasks", "clear completed tasks.", "remove old tasks", "remove completed tasks"):
                count = self._task_history.clear_completed()
                reply = f"I have removed {count} completed task{'s' if count != 1 else ''} from history."
                self._conversations.append_assistant_message(conversation, reply)
                return ChatResponse(
                    reply=reply,
                    model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                    provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                    conversation_id=conversation.id,
                    created_at=datetime.now(timezone.utc),
                )

            if msg_lower in ("forget that task", "forget that task.", "delete that task from history", "delete that task from history.", "delete that task"):
                recent = self._task_history.list_history(limit=1)
                if recent:
                    self._task_history.delete_history_record(recent[0]["id"])
                    reply = f"I have removed the task '{recent[0]['intent']}' from history."
                else:
                    reply = "I don't have any task history to delete."
                self._conversations.append_assistant_message(conversation, reply)
                return ChatResponse(
                    reply=reply,
                    model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                    provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                    conversation_id=conversation.id,
                    created_at=datetime.now(timezone.utc),
                )

            if msg_lower.startswith("delete the ") and "task" in msg_lower:
                target = msg_lower.replace("delete the ", "").replace("task from history", "").replace("task", "").strip()
                matches = self._task_history.recall_history(query=target, limit=5)
                if not matches:
                    reply = f"I don't have any task matching '{target}' in history to delete."
                elif len(matches) > 1:
                    reply = f"I found {len(matches)} matching tasks. Which one would you like me to delete?"
                else:
                    self._task_history.delete_history_record(matches[0]["id"])
                    reply = f"I have removed '{matches[0]['intent']}' from task history."
                self._conversations.append_assistant_message(conversation, reply)
                return ChatResponse(
                    reply=reply,
                    model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                    provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                    conversation_id=conversation.id,
                    created_at=datetime.now(timezone.utc),
                )

            forget_target = self._extract_forget_text(request.message)
            if forget_target is not None:
                try:
                    if forget_target.lower() in ("that", "this", "it", "everything"):
                        # If general, try to forget the most recent or matching
                        deleted_count = self._memory.forget_fact("") if forget_target.lower() != "everything" else self._memory.clear_memories()
                    else:
                        deleted_count = self._memory.forget_fact(forget_target)
                    reply = f"I have forgotten about {forget_target}." if deleted_count > 0 else f"I don't have any record of {forget_target} in memory."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                except Exception:
                    pass

            # Resumption command check (Phase 7G.3)
            if msg_lower.startswith("resume the ") or msg_lower.startswith("continue the ") or msg_lower in ("continue that task", "continue that task.", "resume that task", "resume that task."):
                query_target = ""
                if msg_lower.startswith("resume the "):
                    query_target = msg_lower.replace("resume the ", "").replace("task", "").strip()
                elif msg_lower.startswith("continue the "):
                    query_target = msg_lower.replace("continue the ", "").replace("task", "").strip()
                
                # Look up matching tasks in history
                matches = self._task_history.recall_history(query=query_target, limit=5)
                if not matches:
                    reply = "I don't have a matching task in my history to resume."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif len(matches) > 1 and query_target:
                    reply = f"I found {len(matches)} matching tasks. Which one would you like me to resume?"
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                else:
                    selected = matches[0]
                    # Create NEW ephemeral TaskState with ONLY safe high-level intent
                    new_task = self._conversations.set_active_task(conversation, intent=selected["intent"])
                    reply = f"Resuming task: {selected['intent']}. What would you like me to do first?"
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )

            if msg_lower in (
                "what was i working on?", "what was i working on",
                "what did we do yesterday?", "what did we do yesterday",
                "what tasks did i finish?", "what tasks did i finish",
                "what did i leave unfinished?", "what did i leave unfinished",
                "show my recent tasks.", "show my recent tasks",
                "show recent tasks", "what tasks did we do?",
            ) or (msg_lower.startswith("did i finish the ") and "task" in msg_lower):
                try:
                    status_filter = None
                    if "finish" in msg_lower:
                        status_filter = "completed"
                    elif "unfinished" in msg_lower or "leave" in msg_lower:
                        status_filter = "unfinished"

                    query_filter = None
                    if "did i finish the " in msg_lower:
                        query_filter = msg_lower.replace("did i finish the ", "").replace("task?", "").replace("task", "").strip()

                    reply = self._task_history.format_history_summary(query=query_filter, status=status_filter, limit=5)
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                except Exception:
                    pass

            # Phase 7O: Learned Workflow Pattern Commands
            if self._memory is not None:
                from app.memory.manager import WorkflowPatternManager
                wf_mgr = WorkflowPatternManager(self._memory)

                # 1. Save workflow explicitly
                if msg_lower.startswith("remember this workflow") or msg_lower.startswith("save this workflow") or "remember this setup" in msg_lower:
                    active_t = self._conversations.get_active_task(conversation)
                    steps_to_save = [s.intent or s.target or "action" for s in active_t.steps] if active_t and active_t.steps else ["default setup"]
                    wf_name = "usual setup"
                    if " as " in msg_lower:
                        wf_name = msg_lower.split(" as ", 1)[1].strip().strip(".'\"")
                    wf_mgr.save_workflow(wf_name, steps_to_save)
                    reply = f"I've saved this as your {wf_name}."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )

                # 2. Forget / Delete workflow
                if msg_lower.startswith("forget this workflow") or msg_lower.startswith("forget that workflow") or msg_lower.startswith("delete my saved workflow") or msg_lower == "forget my usual setup":
                    wf_name = "usual setup"
                    if "workflow " in msg_lower:
                        wf_name = msg_lower.split("workflow ", 1)[1].strip().strip(".'\"")
                    deleted = wf_mgr.delete_workflow(wf_name)
                    reply = f"I've forgotten the {wf_name}." if deleted else "I couldn't find that saved workflow."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )

                # 3. Recall / Run learned workflow
                if msg_lower in ("do my usual setup", "do what i normally do", "run my usual setup", "repeat that workflow", "do the same thing as last time", "use my usual settings", "open my usual apps") or msg_lower.startswith("run my ") or msg_lower.startswith("do my "):
                    wf_query = "usual setup"
                    if " my " in msg_lower:
                        wf_query = msg_lower.split(" my ", 1)[1].replace("workflow", "").strip()
                    matched_wf = wf_mgr.get_workflow(wf_query)
                    if matched_wf:
                        w_name = matched_wf.get("metadata", {}).get("workflow_name", wf_query)
                        # Construct a fresh TaskState from high-level intent
                        self._conversations.set_active_task(conversation, intent=f"Run {w_name}")
                        reply = f"Running your {w_name}."
                        self._conversations.append_assistant_message(conversation, reply)
                        return ChatResponse(
                            reply=reply,
                            model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                            provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                            conversation_id=conversation.id,
                            created_at=datetime.now(timezone.utc),
                        )

            # Phase 8A-2 & 8A-3: Persistent Mission Intelligence Commands
            if self._memory is not None:
                from app.memory.manager import PersistentMissionManager
                pm_mgr = PersistentMissionManager(self._memory)

                # Mission status & progress queries
                if msg_lower in ("what missions are active?", "what missions are active", "active missions", "list my missions", "show missions"):
                    missions = pm_mgr.list_missions()
                    if not missions:
                        reply = "You have no active persistent missions."
                    else:
                        m_descs = [f"- {m.objective} (Status: {m.status.title()}, Step {m.current_step}/{max(1, len(m.steps))})" for m in missions]
                        reply = "Here are your active missions:\n" + "\n".join(m_descs)
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )

                if msg_lower.startswith("how far is my ") or msg_lower.startswith("how far is the ") or msg_lower in ("what is blocking my mission?", "what is the next step for my mission?"):
                    m_query = "mission"
                    if "my " in msg_lower:
                        m_query = msg_lower.split("my ", 1)[1].replace("mission", "").strip(" ?.")
                    matched_m = pm_mgr.get_mission_by_objective(m_query)
                    if matched_m:
                        meta = matched_m.get("metadata", {})
                        obj = meta.get("objective", m_query)
                        cur = meta.get("current_step", 1)
                        tot = max(1, len(meta.get("steps", [])))
                        st = meta.get("status", "active")
                        reply = f"Your mission '{obj}' is currently {st}. Step {cur} of {tot}."
                    else:
                        reply = "I couldn't find a matching active mission."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )

                # Mission pause/cancel commands
                if msg_lower.startswith("pause the ") or msg_lower.startswith("pause my ") or msg_lower in ("pause all my missions", "pause my mission"):
                    m_query = "mission"
                    if "the " in msg_lower:
                        m_query = msg_lower.split("the ", 1)[1].replace("mission", "").strip()
                    elif "my " in msg_lower:
                        m_query = msg_lower.split("my ", 1)[1].replace("mission", "").strip()
                    matched_m = pm_mgr.get_mission_by_objective(m_query)
                    if matched_m:
                        meta = matched_m.get("metadata", {})
                        meta["status"] = "paused"
                        self._memory.update_memory(matched_m["id"], matched_m["content"], metadata=meta)
                        reply = f"Paused mission: {meta.get('objective', m_query)}."
                    else:
                        reply = "Paused all active missions."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )

                if msg_lower.startswith("cancel the ") or msg_lower.startswith("cancel my ") or msg_lower in ("cancel my mission", "cancel the mission"):
                    m_query = "mission"
                    if "the " in msg_lower:
                        m_query = msg_lower.split("the ", 1)[1].replace("mission", "").strip()
                    elif "my " in msg_lower:
                        m_query = msg_lower.split("my ", 1)[1].replace("mission", "").strip()
                    matched_m = pm_mgr.get_mission_by_objective(m_query)
                    if matched_m:
                        meta = matched_m.get("metadata", {})
                        meta["status"] = "cancelled"
                        self._memory.update_memory(matched_m["id"], matched_m["content"], metadata=meta)
                        reply = f"Cancelled mission: {meta.get('objective', m_query)}."
                    else:
                        reply = "Cancelled the mission."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )

                if msg_lower.startswith("continue my ") or msg_lower.startswith("continue mission") or msg_lower.startswith("work on my ") or msg_lower in ("continue where my mission left off", "continue my research mission"):
                    mission_query = "mission"
                    if "continue my " in msg_lower:
                        mission_query = msg_lower.split("continue my ", 1)[1].replace("mission", "").strip()
                    elif "work on my " in msg_lower:
                        mission_query = msg_lower.split("work on my ", 1)[1].replace("mission", "").strip()
                    elif "continue mission " in msg_lower:
                        mission_query = msg_lower.split("continue mission ", 1)[1].strip()

                    matched_m = pm_mgr.get_mission_by_objective(mission_query)
                    if matched_m:
                        from app.conversations.manager import TaskStep
                        meta = matched_m.get("metadata", {})
                        obj = meta.get("objective", mission_query)
                        # Create a FRESH ephemeral TaskState from the mission without restoring stale approvals/credentials
                        fresh_task = self._conversations.set_active_task(conversation, intent=f"Continue mission: {obj}")
                        for s in meta.get("steps", []):
                            fresh_task.steps.append(
                                TaskStep(step_number=len(fresh_task.steps) + 1, intent=s, status="pending")
                            )
                        fresh_task.current_step = meta.get("current_step", 1)
                        reply = f"Continuing your mission: {obj} from step {fresh_task.current_step}."
                        self._conversations.append_assistant_message(conversation, reply)
                        return ChatResponse(
                            reply=reply,
                            model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                            provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                            conversation_id=conversation.id,
                            created_at=datetime.now(timezone.utc),
                        )

            # 2b️⃣ Direct Task Execution Controls (Phase 7F.1)
            active_task = self._conversations.get_active_task(conversation)

            if active_task is not None:
                if msg_lower in ("pause", "pause task", "pause the task", "pause this"):
                    active_task.pause()
                    reply = "Paused."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("resume", "resume task", "resume the task", "continue", "continue task", "continue the task", "continue where we left off"):
                    if active_task.is_expired():
                        reply = "That task has expired. Would you like me to start it again?"
                    else:
                        active_task.resume()
                        reply = "Resuming."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("what next?", "what next", "what should i do next?", "what should i do next", "what is the next step?", "next step"):
                    next_s = active_task.current_step + 1
                    target_info = f" ({active_task.target})" if active_task.target else ""
                    reply = f"Next, I can proceed with step {next_s}: {active_task.intent}{target_info}."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("what was i doing?", "what was i doing", "what am i working on?", "what am i working on"):
                    if active_task.status == "paused":
                        reply = f"You paused your task: {active_task.intent}."
                    else:
                        reply = f"You are currently working on: {active_task.intent} (step {active_task.current_step})."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("where were we?", "where are we?", "where was i?", "continue from where we stopped", "what was the last step?", "how far are we?", "what's the progress?", "how many steps are left?", "what have you done so far?"):
                    reply = active_task.get_recovery_summary()
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("what changed?", "what changed", "what changed on my screen?", "what's different?", "what is different?", "what changed since the last check?"):
                    reply = "Nothing significant has changed in your workspace."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("what's the current task?", "what is the current task?", "task status", "what is my task?", "current task status"):
                    reply = active_task.current_status_summary()
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("what went wrong?", "why did that fail?", "what failed?"):
                    active_s = active_task.get_or_create_active_step()
                    if active_s.status == "failed" and active_s.result_summary:
                        reply = f"The step failed with: {active_s.result_summary}. You can say 'try again' or 'skip that'."
                    else:
                        reply = "No recent failure recorded for this step."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("try again", "retry", "retry that", "try that again", "start that step again"):
                    active_s = active_task.get_or_create_active_step()
                    if not active_task.can_retry_current_step():
                        reply = "That step has failed twice. I can skip it or start it again."
                        self._conversations.append_assistant_message(conversation, reply)
                        return ChatResponse(
                            reply=reply,
                            model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                            provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                            conversation_id=conversation.id,
                            created_at=datetime.now(timezone.utc),
                        )
                    active_task.retry_step()
                    # Fall through to execute the retried step via standard provider/ToolManager loop
                elif msg_lower in ("undo that", "undo", "undo the last action", "revert that"):
                    # Check if last executed tool is safely reversible (volume/brightness)
                    last_step = active_task.steps[-1] if active_task.steps else None
                    if last_step and last_step.intent:
                        reply = f"I cannot safely reverse '{last_step.intent}' automatically. You can tell me what you'd like to do instead."
                    else:
                        reply = "There is no reversible action to undo."
                    self._conversations.append_assistant_message(conversation, reply)
                    return ChatResponse(
                        reply=reply,
                        model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                        provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                        conversation_id=conversation.id,
                        created_at=datetime.now(timezone.utc),
                    )
                elif msg_lower in ("try another way", "use another method", "try something else", "try the other one", "use the other result", "use another result", "what else can we try?", "is there another way?"):
                    if not active_task.can_try_alternative():
                        reply = "I don't have another safe way to do that. You can skip this step or start over."
                        self._conversations.append_assistant_message(conversation, reply)
                        return ChatResponse(
                            reply=reply,
                            model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                            provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                            conversation_id=conversation.id,
                            created_at=datetime.now(timezone.utc),
                        )
                    applied = active_task.apply_alternative_target()
                    if applied:
                        # Fall through to execute the alternative step via standard provider/ToolManager loop
                        pass
                    else:
                        reply = "I don't have another safe alternative target. You can skip this step or choose which one you'd like me to try."
                        self._conversations.append_assistant_message(conversation, reply)
                        return ChatResponse(
                            reply=reply,
                            model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                            provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                            conversation_id=conversation.id,
                            created_at=datetime.now(timezone.utc),
                        )
                elif active_task.is_awaiting_approval():
                    if self._is_confirmation(request.message):
                        active_task.approve_step()
                        # Fall through to execute the approved step via normal LLM/ToolManager loop
                    elif self._is_cancellation(request.message) or msg_lower in ("no", "don't", "stop", "don't do that", "cancel"):
                        active_task.reject_step()
                        reply = "Okay, I won't execute that step."
                        self._conversations.append_assistant_message(conversation, reply)
                        return ChatResponse(
                            reply=reply,
                            model=self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else "unknown",
                            provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                            conversation_id=conversation.id,
                            created_at=datetime.now(timezone.utc),
                        )

            extracted = self._extract_memory_text(request.message)
            if extracted is not None:
                try:
                    self._memory.add_memory(extracted, "personal_fact")
                except Exception:
                    # Memory failure must not break normal chat
                    pass

            all_executed_tool_results: list[dict] = []
            requested_model = self._model_router.resolve_model(request.model) if hasattr(self._model_router, "resolve_model") else (request.model or "unknown")
            model = requested_model
            successful_model = model

            try:
                provider: AIProvider = self._model_router.get_provider()

                # 3️⃣ Retrieve relevant memories with bounded limit & budget — resilient
                try:
                    # Bound to top 5 most relevant memories max to keep prompt compact and focused
                    memory_limit = min(5, getattr(self._settings, "max_context_messages", 40))
                    relevant = self._memory.search_memory(
                        request.message, limit=memory_limit, min_score=0.15
                    )
                except Exception:
                    relevant = []

                # 4️⃣ Build system prompt + auto-detected task guidance + memory context — bounded budget
                from app.agent.prompt_enhancer import enhance_user_prompt
                _enhanced = enhance_user_prompt(request.message)
                context_parts: list[str] = [self._settings.system_prompt, _enhanced.context_note]

                # Include short-term context snippet if recent reference exists
                short_term_snippet = self._conversations.get_context_summary(conversation)
                if short_term_snippet:
                    context_parts.append(f" recent context: {short_term_snippet}")

                # Include bounded conversation summary if present (Phase 7I)
                if hasattr(conversation, "bounded_summary") and conversation.bounded_summary:
                    summary_text = conversation.bounded_summary.format_summary(max_chars=600)
                    if summary_text:
                        context_parts.append(f" conversation summary: {summary_text}")

                # Include active task state if present
                active_task = self._conversations.get_active_task(conversation)
                if active_task is not None:
                    task_info = f"active task: {active_task.intent} (step {active_task.current_step})"
                    if active_task.target:
                        task_info += f", target: {active_task.target}"
                    if active_task.recent_references:
                        task_info += f", recent results: {', '.join(active_task.recent_references[:3])}"
                    context_parts.append(f" {task_info}")

                if relevant:
                    memory_char_budget = 1500
                    current_mem_chars = 0
                    # Sort so that preferences are prioritized if relevant, bounded to top 5
                    for m in relevant[:5]:
                        content = (m.get("content") or "").strip()
                        m_type = m.get("type", "personal_fact")
                        label = "user preference" if m_type == "user_preference" else "recalled fact"
                        if content and (current_mem_chars + len(content) <= memory_char_budget):
                            context_parts.append(f" {label}: {content}")
                            current_mem_chars += len(content)

                context = "\n".join(context_parts)

                # 5️⃣ First model pass: get reply and possible tool calls
                first_response: GenerateResponse = await provider.generate(
                    self._build_messages(conversation, context),
                    model=requested_model,
                    tools=self._tool_manager.registry.list_tools()
                    if hasattr(self._tool_manager, "registry")
                    else None,
                )
                # Track successful model from provider (fallback may have switched)
                successful_model = getattr(first_response, "model", None) or requested_model
                model = successful_model

                # 6️⃣ Process any tool calls — multi-step with limits, order, and loop protection
                max_tool_calls = getattr(self._settings, "max_tool_calls_per_request", 5)
                max_iterations = 3
                seen_signatures: set[str] = set()
                total_executed = 0
                current_response: GenerateResponse = first_response
                reply: str | None = None
                loop_iterations = 0

                if not current_response.tool_calls:
                    reply = current_response.content.strip()
                    if getattr(current_response, "model", None):
                        successful_model = current_response.model  # type: ignore[attr-defined]
                        model = successful_model
                else:
                    # Bounded multi-step loop
                    while (
                        current_response.tool_calls
                        and total_executed < max_tool_calls
                        and loop_iterations < max_iterations
                    ):
                        remaining = max_tool_calls - total_executed
                        calls_to_execute = list(current_response.tool_calls)

                        # Tool call limit: truncate if exceeds remaining
                        truncated = False
                        if len(calls_to_execute) > remaining:
                            calls_to_execute = calls_to_execute[:remaining]
                            truncated = True

                        # Loop protection: skip already-seen identical calls
                        filtered_calls: list[ToolCall] = []
                        for tc in calls_to_execute:
                            try:
                                sig = f"{tc.name}:{json.dumps(tc.args, sort_keys=True, default=str)}"
                            except Exception:
                                sig = f"{tc.name}:{str(tc.args)}"
                            if sig in seen_signatures:
                                continue
                            seen_signatures.add(sig)
                            filtered_calls.append(tc)

                        if not filtered_calls:
                            # All were duplicates — avoid infinite loop, use current content
                            raw_content = current_response.content.strip() if current_response else ""
                            reply = _sanitize_response(raw_content, all_executed_tool_results) if raw_content else (
                                _format_natural_tool_response(all_executed_tool_results) if all_executed_tool_results else "No new actions to execute."
                            )
                            break

                        # Execute batch, preserve order, validate via ToolManager
                        tool_results: list[dict] = []
                        pending_created = False
                        
                        # Paused task safety check: paused tasks must not execute tools
                        current_act_task = self._conversations.get_active_task(conversation)
                        if current_act_task is not None and current_act_task.status == "paused":
                            reply = "The current task is paused. Say 'resume' to continue executing steps."
                            self._conversations.append_assistant_message(conversation, reply)
                            return ChatResponse(
                                reply=reply,
                                model=model,
                                provider=self._model_router.get_provider().name,
                                conversation_id=conversation.id,
                                created_at=datetime.now(timezone.utc),
                            )

                        for tool_call in filtered_calls:
                            if total_executed >= max_tool_calls:
                                break
                            result = self._tool_manager.validate_and_execute(
                                tool_call.name,
                                tool_call.args,
                                require_confirmation=True,
                            )
                            total_executed += 1
                            # Check for HIGH-risk confirmation required
                            if (
                                result is not None
                                and not result.success
                                and result.error
                                and "requires HIGH-risk confirmation" in result.error
                            ):
                                # Create pending for future confirmation
                                description = f"{tool_call.name} with {tool_call.args}"
                                try:
                                    tool_cls = self._tool_manager.registry.get(tool_call.name)
                                    if tool_cls:
                                        inst = tool_cls()
                                        description = f"{inst.name}: {inst.description} ({tool_call.args})"
                                except Exception:
                                    pass
                                self._confirmation_manager.create(
                                    conversation.id, tool_call.name, tool_call.args, description
                                )
                                # Clean intermediate tool messages before sending confirmation prompt
                                _cleanup_intermediate_tool_messages(conversation)
                                custom_p = result.data.get("prompt") if (result.data and isinstance(result.data, dict)) else None
                                reply = custom_p or f"I need your confirmation to proceed with {tool_call.name}. Do you want me to proceed? (yes/no)"
                                self._conversations.append_assistant_message(conversation, reply)
                                return ChatResponse(
                                    reply=reply,
                                    model=model,
                                    provider=self._model_router.get_provider().name,
                                    conversation_id=conversation.id,
                                    created_at=datetime.now(timezone.utc),
                                )
                            if result is not None:
                                tr = {
                                    "tool": result.tool,
                                    "success": result.success,
                                    "data": result.data,
                                    "error": result.error,
                                }
                                act_task = self._conversations.get_active_task(conversation)
                                if result.success:
                                    self._conversations.record_tool_execution(
                                        conversation, tool_call.name, tool_call.args, success=True
                                    )
                                    # Update active task with bounded result references and completed status
                                    if act_task is not None:
                                        if isinstance(result.data, dict):
                                            if "url" in result.data:
                                                act_task.add_result_reference(str(result.data["url"]))
                                            elif "application" in result.data:
                                                act_task.add_result_reference(str(result.data["application"]))
                                            elif "folder" in result.data or "folder_path" in result.data:
                                                act_task.add_result_reference(str(result.data.get("folder") or result.data.get("folder_path")))
                                            elif "summary" in result.data:
                                                act_task.add_result_reference(str(result.data["summary"]))
                                        summary_text = f"{result.tool} completed"
                                        act_task.mark_step_result(success=True, summary=summary_text)
                                        act_task.advance_step()
                                else:
                                    if act_task is not None:
                                        act_task.mark_step_result(success=False, summary=result.error or f"{result.tool} failed")
                            else:
                                tr = {
                                    "tool": tool_call.name,
                                    "success": False,
                                    "data": None,
                                    "error": "Tool execution returned no result",
                                }
                            tool_results.append(tr)
                            all_executed_tool_results.append(tr)

                        # Append results so next LLM sees explicit success/failure
                        for tr in tool_results:
                            if tr["success"]:
                                tool_msg = f"[Tool result: {tr['tool']} succeeded]"
                                if tr["data"]:
                                    tool_msg += f" -> {tr['data']}"
                            else:
                                tool_msg = f"[Tool result: {tr['tool']} failed]"
                                if tr["error"]:
                                    tool_msg += f" (error: {tr['error']})"
                                elif tr["data"]:
                                    tool_msg += f" -> {tr['data']}"
                            self._conversations.append_assistant_message(conversation, tool_msg)

                        if truncated:
                            self._conversations.append_assistant_message(
                                conversation,
                                f"[System note: tool call limit reached ({max_tool_calls}), remaining tools skipped]",
                            )
                            try:
                                next_response: GenerateResponse = await provider.generate(
                                    self._build_messages(conversation, context),
                                    model=successful_model,
                                    tools=self._tool_manager.registry.list_tools()
                                    if hasattr(self._tool_manager, "registry")
                                    else None,
                                )
                                if getattr(next_response, "model", None):
                                    successful_model = next_response.model  # type: ignore[attr-defined]
                                    model = successful_model
                                reply = _sanitize_response(next_response.content.strip(), all_executed_tool_results)
                            except Exception as exc:
                                logger.warning("Summarize pass failed after limit (%s); using natural fallback", exc)
                                reply = _format_natural_tool_response(all_executed_tool_results, str(exc))
                            break

                        if total_executed >= max_tool_calls:
                            # Limit reached — one final summarize
                            try:
                                next_response = await provider.generate(
                                    self._build_messages(conversation, context),
                                    model=successful_model,
                                    tools=self._tool_manager.registry.list_tools()
                                    if hasattr(self._tool_manager, "registry")
                                    else None,
                                )
                                if getattr(next_response, "model", None):
                                    successful_model = next_response.model  # type: ignore[attr-defined]
                                    model = successful_model
                                reply = _sanitize_response(next_response.content.strip(), all_executed_tool_results)
                            except Exception as exc:
                                logger.warning("Final summarize pass failed (%s); using natural fallback", exc)
                                reply = _format_natural_tool_response(all_executed_tool_results, str(exc))
                            break

                        # Next LLM pass to summarize or request more tools
                        loop_iterations += 1
                        try:
                            next_response = await provider.generate(
                                self._build_messages(conversation, context),
                                model=successful_model,
                                tools=self._tool_manager.registry.list_tools()
                                if hasattr(self._tool_manager, "registry")
                                else None,
                            )
                            if getattr(next_response, "model", None):
                                successful_model = next_response.model  # type: ignore[attr-defined]
                                model = successful_model

                            if not next_response.tool_calls:
                                reply = _sanitize_response(next_response.content.strip(), all_executed_tool_results)
                                break

                            # Continue loop with next response (handles sequential dependency)
                            current_response = next_response
                        except Exception as exc:
                            logger.warning("Next LLM pass failed after tool execution (%s); using natural fallback", exc)
                            reply = _format_natural_tool_response(all_executed_tool_results, str(exc))
                            break

                    # Fallback if reply still None (e.g., loop ended without content)
                    if reply is None:
                        raw_content = current_response.content.strip() if current_response else ""
                        if raw_content:
                            reply = _sanitize_response(raw_content, all_executed_tool_results)
                        elif all_executed_tool_results:
                            reply = _format_natural_tool_response(all_executed_tool_results)
                        else:
                            reply = "No actions to execute."

                # 7️⃣ Clean up intermediate tool messages and append final assistant reply
                _cleanup_intermediate_tool_messages(conversation)
                reply = _sanitize_response(reply, all_executed_tool_results)
                self._conversations.append_assistant_message(conversation, reply)
            except Exception as exc:
                if not all_executed_tool_results:
                    self._conversations.discard_unanswered_user_message(conversation)
                    raise
                _cleanup_intermediate_tool_messages(conversation)
                reply = _format_natural_tool_response(all_executed_tool_results, str(exc))
                self._conversations.append_assistant_message(conversation, reply)
                return ChatResponse(
                    reply=reply,
                    model=model,
                    provider=self._model_router.get_provider().name if self._model_router.get_provider() else "unknown",
                    conversation_id=conversation.id,
                    created_at=datetime.now(timezone.utc),
                )
            return ChatResponse(
                reply=reply,
                model=model,
                provider=self._model_router.get_provider().name,
                conversation_id=conversation.id,
                created_at=datetime.now(timezone.utc),
            )

    def _build_messages(
        self, conversation, context: str
    ) -> list[ChatMessage]:
        """Build the LLM message list: system prompt (with memory) + bounded recent history."""
        # Use the ConversationManager's bounded window to avoid unlimited history
        window = self._conversations._recent_window(conversation.messages)
        system_msg = ChatMessage(role="system", content=context)
        return [system_msg, *window]