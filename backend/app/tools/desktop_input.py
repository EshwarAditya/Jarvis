from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from .input_controller import HOTKEY_KEYS_VK, SAFE_KEYS_VK, get_input_backend
from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.desktop_input")

# Security and Safety Constants
MAX_TYPE_TEXT_LENGTH = 500
MIN_INPUT_INTERVAL_SECONDS = 0.05  # Rate limit between desktop inputs

_last_input_timestamp = 0.0


def _check_rate_limit() -> None:
    global _last_input_timestamp
    now = time.time()
    elapsed = now - _last_input_timestamp
    if elapsed < MIN_INPUT_INTERVAL_SECONDS:
        time.sleep(MIN_INPUT_INTERVAL_SECONDS - elapsed)
    _last_input_timestamp = time.time()


class MouseMoveTool(ToolInterface):
    """Safely move the mouse cursor to specific coordinates on screen."""

    @property
    def name(self) -> str:
        return "mouse_move"

    @property
    def description(self) -> str:
        return "Move the mouse cursor to specified (x, y) pixel coordinates within the screen bounds."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["x", "y"],
            "properties": {
                "x": {"type": "integer", "description": "X coordinate in pixels from top-left"},
                "y": {"type": "integer", "description": "Y coordinate in pixels from top-left"},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        x = args.get("x")
        y = args.get("y")
        if not isinstance(x, int) or not isinstance(y, int):
            return False
        if x < 0 or y < 0:
            return False
        backend = get_input_backend()
        screen_w, screen_h = backend.get_screen_size()
        if x > screen_w or y > screen_h:
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        x = kwargs.get("x")
        y = kwargs.get("y")
        if not isinstance(x, int) or not isinstance(y, int):
            return ToolResult(success=False, tool=self.name, error="Coordinates x and y must be integers.")

        backend = get_input_backend()
        screen_w, screen_h = backend.get_screen_size()
        if x < 0 or y < 0 or x > screen_w or y > screen_h:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Coordinates ({x}, {y}) are outside the screen bounds (0..{screen_w}, 0..{screen_h}).",
            )

        _check_rate_limit()
        try:
            success = backend.mouse_move(x, y)
            if success:
                return ToolResult(success=True, tool=self.name, data={"x": x, "y": y, "moved": True})
            return ToolResult(success=False, tool=self.name, error="Failed to move mouse cursor.")
        except Exception as exc:
            logger.warning("Mouse move failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Could not move mouse cursor.")


class MouseClickTool(ToolInterface):
    """Safely click the mouse button (left, right, or double click)."""

    @property
    def name(self) -> str:
        return "mouse_click"

    @property
    def description(self) -> str:
        return "Click a mouse button (left, right, double click) at the current cursor position or optional (x, y) coordinates."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "button": {
                    "type": "string",
                    "enum": ["left", "right", "double"],
                    "description": "Click type: 'left' (default), 'right', or 'double'",
                },
                "x": {"type": "integer", "description": "Optional X coordinate to click"},
                "y": {"type": "integer", "description": "Optional Y coordinate to click"},
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        button = args.get("button", "left")
        if not isinstance(button, str) or button.lower() not in ("left", "right", "double"):
            return False
        x = args.get("x")
        y = args.get("y")
        if x is not None or y is not None:
            if not isinstance(x, int) or not isinstance(y, int):
                return False
            backend = get_input_backend()
            screen_w, screen_h = backend.get_screen_size()
            if x < 0 or y < 0 or x > screen_w or y > screen_h:
                return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        button = str(kwargs.get("button", "left")).lower().strip()
        if button not in ("left", "right", "double"):
            return ToolResult(success=False, tool=self.name, error="Invalid button type. Allowed: left, right, double.")

        backend = get_input_backend()
        x = kwargs.get("x")
        y = kwargs.get("y")
        if x is not None and y is not None:
            if not isinstance(x, int) or not isinstance(y, int):
                return ToolResult(success=False, tool=self.name, error="Coordinates must be integers.")
            screen_w, screen_h = backend.get_screen_size()
            if x < 0 or y < 0 or x > screen_w or y > screen_h:
                return ToolResult(success=False, tool=self.name, error="Coordinates are outside screen bounds.")
            backend.mouse_move(x, y)

        _check_rate_limit()
        try:
            if button == "double":
                success = backend.mouse_click(button="left", clicks=2)
            elif button == "right":
                success = backend.mouse_click(button="right", clicks=1)
            else:
                success = backend.mouse_click(button="left", clicks=1)

            if success:
                return ToolResult(success=True, tool=self.name, data={"button": button, "clicked": True})
            return ToolResult(success=False, tool=self.name, error="Failed to perform mouse click.")
        except Exception as exc:
            logger.warning("Mouse click failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Could not perform mouse click.")


class MouseScrollTool(ToolInterface):
    """Safely scroll the vertical mouse wheel."""

    @property
    def name(self) -> str:
        return "mouse_scroll"

    @property
    def description(self) -> str:
        return "Scroll the mouse wheel up (positive amount) or down (negative amount)."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["amount"],
            "properties": {
                "amount": {
                    "type": "integer",
                    "description": "Number of scroll clicks. Positive to scroll up, negative to scroll down (e.g. -3 for scrolling down).",
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        amount = args.get("amount")
        if not isinstance(amount, int):
            return False
        # Limit single scroll amount between -50 and 50
        if amount < -50 or amount > 50:
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        amount = kwargs.get("amount")
        if not isinstance(amount, int):
            return ToolResult(success=False, tool=self.name, error="Scroll amount must be an integer.")

        if amount < -50 or amount > 50:
            return ToolResult(success=False, tool=self.name, error="Scroll amount must be between -50 and 50.")

        _check_rate_limit()
        try:
            backend = get_input_backend()
            success = backend.mouse_scroll(amount)
            if success:
                return ToolResult(success=True, tool=self.name, data={"amount": amount, "scrolled": True})
            return ToolResult(success=False, tool=self.name, error="Failed to scroll mouse.")
        except Exception as exc:
            logger.warning("Mouse scroll failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Could not perform mouse scroll.")


class KeyboardTypeTool(ToolInterface):
    """Safely type text into the currently focused application."""

    @property
    def name(self) -> str:
        return "keyboard_type"

    @property
    def description(self) -> str:
        return "Type text into the currently active/focused desktop window or application."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["text"],
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to type (up to 500 characters)",
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        text = args.get("text")
        if not isinstance(text, str):
            return False
        if len(text) > MAX_TYPE_TEXT_LENGTH:
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        text = kwargs.get("text")
        if not isinstance(text, str):
            return ToolResult(success=False, tool=self.name, error="Text must be a string.")

        if len(text) > MAX_TYPE_TEXT_LENGTH:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Text exceeds maximum typing limit of {MAX_TYPE_TEXT_LENGTH} characters.",
            )

        _check_rate_limit()
        try:
            backend = get_input_backend()
            success = backend.type_text(text)
            if success:
                return ToolResult(success=True, tool=self.name, data={"length": len(text), "typed": True})
            return ToolResult(success=False, tool=self.name, error="Failed to type text.")
        except Exception as exc:
            logger.warning("Keyboard type failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Could not type text.")


class KeyboardPressKeyTool(ToolInterface):
    """Safely press a single allowlisted key into the currently focused application."""

    @property
    def name(self) -> str:
        return "keyboard_press_key"

    @property
    def description(self) -> str:
        return (
            "Press a safe allowlisted key in the active application. "
            "Allowed keys: Enter, Escape, Tab, Backspace, Space, Up, Down, Left, Right."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["key"],
            "properties": {
                "key": {
                    "type": "string",
                    "enum": ["enter", "escape", "tab", "backspace", "space", "up", "down", "left", "right"],
                    "description": "Safe key name to press",
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        key = args.get("key")
        if not isinstance(key, str) or not key.strip():
            return False
        return key.strip().lower() in SAFE_KEYS_VK

    def execute(self, **kwargs) -> ToolResult:
        key = kwargs.get("key")
        if not isinstance(key, str):
            return ToolResult(success=False, tool=self.name, error="Key must be a string.")

        normalized = key.strip().lower()
        if normalized not in SAFE_KEYS_VK:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Key '{key}' is not permitted. Allowed: {sorted(list(SAFE_KEYS_VK.keys()))}",
            )

        _check_rate_limit()
        try:
            backend = get_input_backend()
            success = backend.press_key(normalized)
            if success:
                return ToolResult(success=True, tool=self.name, data={"key": normalized, "pressed": True})
            return ToolResult(success=False, tool=self.name, error=f"Failed to press key '{key}'.")
        except Exception as exc:
            logger.warning("Key press failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error=f"Could not press key '{key}'.")


class MouseDragTool(ToolInterface):
    """Safely drag mouse from start coordinates to end coordinates."""

    @property
    def name(self) -> str:
        return "mouse_drag"

    @property
    def description(self) -> str:
        return "Drag mouse cursor from (start_x, start_y) to (end_x, end_y) with a specific mouse button held down."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["start_x", "start_y", "end_x", "end_y"],
            "properties": {
                "start_x": {"type": "integer", "description": "Starting X coordinate"},
                "start_y": {"type": "integer", "description": "Starting Y coordinate"},
                "end_x": {"type": "integer", "description": "Ending X coordinate"},
                "end_y": {"type": "integer", "description": "Ending Y coordinate"},
                "button": {
                    "type": "string",
                    "enum": ["left", "right"],
                    "description": "Mouse button to hold during drag (default: left)",
                },
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        for coord_name in ("start_x", "start_y", "end_x", "end_y"):
            val = args.get(coord_name)
            if not isinstance(val, int) or val < 0:
                return False
        button = args.get("button", "left")
        if not isinstance(button, str) or button.lower() not in ("left", "right"):
            return False

        backend = get_input_backend()
        screen_w, screen_h = backend.get_screen_size()
        if (
            args["start_x"] > screen_w
            or args["start_y"] > screen_h
            or args["end_x"] > screen_w
            or args["end_y"] > screen_h
        ):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        start_x = kwargs.get("start_x")
        start_y = kwargs.get("start_y")
        end_x = kwargs.get("end_x")
        end_y = kwargs.get("end_y")
        button = str(kwargs.get("button", "left")).lower().strip()

        if (
            not isinstance(start_x, int)
            or not isinstance(start_y, int)
            or not isinstance(end_x, int)
            or not isinstance(end_y, int)
        ):
            return ToolResult(
                success=False,
                tool=self.name,
                error="Coordinates start_x, start_y, end_x, end_y must be integers.",
            )

        if button not in ("left", "right"):
            return ToolResult(
                success=False,
                tool=self.name,
                error="Invalid button. Allowed buttons: left, right.",
            )

        backend = get_input_backend()
        screen_w, screen_h = backend.get_screen_size()
        for x, y, label in [
            (start_x, start_y, "start"),
            (end_x, end_y, "end"),
        ]:
            if x < 0 or y < 0 or x > screen_w or y > screen_h:
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error=f"{label.capitalize()} coordinates ({x}, {y}) are outside screen bounds (0..{screen_w}, 0..{screen_h}).",
                )

        _check_rate_limit()
        try:
            success = backend.mouse_drag(start_x, start_y, end_x, end_y, button=button)
            if success:
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={
                        "start_x": start_x,
                        "start_y": start_y,
                        "end_x": end_x,
                        "end_y": end_y,
                        "button": button,
                        "dragged": True,
                    },
                )
            return ToolResult(success=False, tool=self.name, error="Failed to drag mouse.")
        except Exception as exc:
            logger.warning("Mouse drag failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Could not drag mouse.")


class KeyboardHotkeyTool(ToolInterface):
    """Safely press a keyboard shortcut / combination of allowlisted keys."""

    @property
    def name(self) -> str:
        return "keyboard_hotkey"

    @property
    def description(self) -> str:
        return (
            "Press a combination of keys together as a hotkey/shortcut (e.g. ['ctrl', 'c'], ['alt', 'tab']). "
            "Keys are pressed in order and released in reverse order."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["keys"],
            "properties": {
                "keys": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of key names to press in combination (e.g. ['ctrl', 'c'])",
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        keys = args.get("keys")
        if not isinstance(keys, list) or not keys or len(keys) > 5:
            return False
        for k in keys:
            if not isinstance(k, str) or k.strip().lower() not in HOTKEY_KEYS_VK:
                return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        keys = kwargs.get("keys")
        if not isinstance(keys, list) or not keys:
            return ToolResult(
                success=False,
                tool=self.name,
                error="Argument 'keys' must be a non-empty list of key names.",
            )

        if len(keys) > 5:
            return ToolResult(
                success=False,
                tool=self.name,
                error="A hotkey may not contain more than 5 keys simultaneously.",
            )

        normalized_keys = []
        for k in keys:
            if not isinstance(k, str):
                return ToolResult(success=False, tool=self.name, error="All keys must be strings.")
            norm = k.strip().lower()
            if norm not in HOTKEY_KEYS_VK:
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error=f"Key '{k}' is not permitted in hotkey combination.",
                )
            normalized_keys.append(norm)

        _check_rate_limit()
        try:
            backend = get_input_backend()
            success = backend.hotkey(normalized_keys)
            if success:
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"keys": normalized_keys, "pressed": True},
                )
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Failed to execute hotkey combination: {normalized_keys}",
            )
        except Exception as exc:
            logger.warning("Keyboard hotkey failed: %s", exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Could not execute hotkey: {exc}",
            )

