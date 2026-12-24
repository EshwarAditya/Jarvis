"""Comprehensive unit tests for computer-action tools in TITAN.

Covers:
- mouse_move
- mouse_click (left, right, double)
- mouse_drag
- mouse_scroll
- keyboard_type
- keyboard_press_key
- keyboard_hotkey
- argument validation and boundary checks
- structured success / failure responses
"""

import pytest
from unittest.mock import patch

from app.tools.input_controller import (
    MockInputBackend,
    get_input_backend,
    set_input_backend,
)
from app.tools.desktop_input import (
    MouseMoveTool,
    MouseClickTool,
    MouseDragTool,
    MouseScrollTool,
    KeyboardTypeTool,
    KeyboardPressKeyTool,
    KeyboardHotkeyTool,
    MAX_TYPE_TEXT_LENGTH,
)


@pytest.fixture(autouse=True)
def use_mock_backend():
    mock_be = MockInputBackend(screen_size=(1920, 1080))
    set_input_backend(mock_be)
    yield mock_be
    set_input_backend(None)


class TestMouseMoveTool:
    def test_move_within_bounds(self, use_mock_backend):
        tool = MouseMoveTool()
        assert tool.validate_args({"x": 500, "y": 400}) is True
        res = tool.execute(x=500, y=400)
        assert res.success is True
        assert res.data == {"x": 500, "y": 400, "moved": True}
        assert use_mock_backend.cursor_pos == (500, 400)

    def test_move_out_of_bounds(self):
        tool = MouseMoveTool()
        assert tool.validate_args({"x": 2000, "y": 400}) is False
        assert tool.validate_args({"x": -10, "y": 100}) is False
        res = tool.execute(x=2500, y=500)
        assert res.success is False
        assert "outside the screen bounds" in res.error

    def test_move_invalid_types(self):
        tool = MouseMoveTool()
        assert tool.validate_args({"x": "500", "y": 400}) is False
        res = tool.execute(x="500", y=400)
        assert res.success is False


class TestMouseClickTool:
    def test_left_click(self, use_mock_backend):
        tool = MouseClickTool()
        assert tool.validate_args({"button": "left"}) is True
        res = tool.execute(button="left")
        assert res.success is True
        assert res.data["clicked"] is True
        assert res.data["button"] == "left"
        assert len(use_mock_backend.actions) == 1
        assert use_mock_backend.actions[0]["action"] == "mouse_click"
        assert use_mock_backend.actions[0]["button"] == "left"
        assert use_mock_backend.actions[0]["clicks"] == 1

    def test_right_click(self, use_mock_backend):
        tool = MouseClickTool()
        assert tool.validate_args({"button": "right"}) is True
        res = tool.execute(button="right")
        assert res.success is True
        assert res.data["button"] == "right"
        assert use_mock_backend.actions[-1]["action"] == "mouse_click"
        assert use_mock_backend.actions[-1]["button"] == "right"
        assert use_mock_backend.actions[-1]["clicks"] == 1

    def test_double_click(self, use_mock_backend):
        tool = MouseClickTool()
        assert tool.validate_args({"button": "double"}) is True
        res = tool.execute(button="double")
        assert res.success is True
        assert res.data["button"] == "double"
        assert use_mock_backend.actions[-1]["action"] == "mouse_click"
        assert use_mock_backend.actions[-1]["button"] == "left"
        assert use_mock_backend.actions[-1]["clicks"] == 2

    def test_click_with_coordinates(self, use_mock_backend):
        tool = MouseClickTool()
        assert tool.validate_args({"x": 200, "y": 300, "button": "left"}) is True
        res = tool.execute(x=200, y=300, button="left")
        assert res.success is True
        assert use_mock_backend.cursor_pos == (200, 300)

    def test_invalid_click_button(self):
        tool = MouseClickTool()
        assert tool.validate_args({"button": "middle"}) is False
        res = tool.execute(button="middle")
        assert res.success is False
        assert "Invalid button type" in res.error


class TestMouseDragTool:
    def test_drag_valid(self, use_mock_backend):
        tool = MouseDragTool()
        assert tool.validate_args({"start_x": 100, "start_y": 100, "end_x": 400, "end_y": 500, "button": "left"}) is True
        res = tool.execute(start_x=100, start_y=100, end_x=400, end_y=500, button="left")
        assert res.success is True
        assert res.data["dragged"] is True
        assert res.data["start_x"] == 100
        assert res.data["end_x"] == 400
        assert use_mock_backend.cursor_pos == (400, 500)
        assert use_mock_backend.actions[-1] == {
            "action": "mouse_drag",
            "start_x": 100,
            "start_y": 100,
            "end_x": 400,
            "end_y": 500,
            "button": "left",
        }

    def test_drag_right_button(self, use_mock_backend):
        tool = MouseDragTool()
        res = tool.execute(start_x=50, start_y=50, end_x=150, end_y=150, button="right")
        assert res.success is True
        assert res.data["button"] == "right"
        assert use_mock_backend.actions[-1]["button"] == "right"

    def test_drag_out_of_bounds(self):
        tool = MouseDragTool()
        assert tool.validate_args({"start_x": 100, "start_y": 100, "end_x": 3000, "end_y": 500}) is False
        res = tool.execute(start_x=100, start_y=100, end_x=3000, end_y=500)
        assert res.success is False
        assert "outside screen bounds" in res.error

    def test_drag_invalid_types(self):
        tool = MouseDragTool()
        assert tool.validate_args({"start_x": "100", "start_y": 100, "end_x": 400, "end_y": 500}) is False
        res = tool.execute(start_x="100", start_y=100, end_x=400, end_y=500)
        assert res.success is False


class TestMouseScrollTool:
    def test_scroll_up_and_down(self, use_mock_backend):
        tool = MouseScrollTool()
        assert tool.validate_args({"amount": 5}) is True
        res_up = tool.execute(amount=5)
        assert res_up.success is True
        assert res_up.data["amount"] == 5

        assert tool.validate_args({"amount": -3}) is True
        res_down = tool.execute(amount=-3)
        assert res_down.success is True
        assert res_down.data["amount"] == -3

        assert use_mock_backend.actions[-1] == {"action": "mouse_scroll", "clicks": -3}

    def test_scroll_limit_exceeded(self):
        tool = MouseScrollTool()
        assert tool.validate_args({"amount": 100}) is False
        assert tool.validate_args({"amount": -80}) is False
        res = tool.execute(amount=100)
        assert res.success is False
        assert "between -50 and 50" in res.error


class TestKeyboardTypeTool:
    def test_type_valid_string(self, use_mock_backend):
        tool = KeyboardTypeTool()
        assert tool.validate_args({"text": "Hello TITAN!"}) is True
        res = tool.execute(text="Hello TITAN!")
        assert res.success is True
        assert res.data["length"] == len("Hello TITAN!")
        assert use_mock_backend.actions[-1] == {"action": "type_text", "text": "Hello TITAN!"}

    def test_type_max_limit_exceeded(self):
        tool = KeyboardTypeTool()
        long_str = "x" * (MAX_TYPE_TEXT_LENGTH + 1)
        assert tool.validate_args({"text": long_str}) is False
        res = tool.execute(text=long_str)
        assert res.success is False
        assert "exceeds maximum typing limit" in res.error


class TestKeyboardPressKeyTool:
    def test_safe_single_key(self, use_mock_backend):
        tool = KeyboardPressKeyTool()
        for k in ["enter", "escape", "tab", "backspace", "space", "up", "down", "left", "right"]:
            assert tool.validate_args({"key": k}) is True
            res = tool.execute(key=k)
            assert res.success is True
            assert res.data["key"] == k

    def test_unpermitted_key(self):
        tool = KeyboardPressKeyTool()
        for dangerous in ["ctrl+alt+del", "shutdown", "format", "alt", "win", "f4"]:
            assert tool.validate_args({"key": dangerous}) is False
            res = tool.execute(key=dangerous)
            assert res.success is False
            assert "not permitted" in res.error


class TestKeyboardHotkeyTool:
    def test_valid_hotkeys(self, use_mock_backend):
        tool = KeyboardHotkeyTool()
        assert tool.validate_args({"keys": ["ctrl", "c"]}) is True
        res = tool.execute(keys=["ctrl", "c"])
        assert res.success is True
        assert res.data["keys"] == ["ctrl", "c"]
        assert use_mock_backend.actions[-1] == {"action": "hotkey", "keys": ["ctrl", "c"]}

        assert tool.validate_args({"keys": ["alt", "tab"]}) is True
        res2 = tool.execute(keys=["alt", "tab"])
        assert res2.success is True
        assert res2.data["keys"] == ["alt", "tab"]

        assert tool.validate_args({"keys": ["ctrl", "shift", "esc"]}) is True
        res3 = tool.execute(keys=["ctrl", "shift", "esc"])
        assert res3.success is True
        assert res3.data["keys"] == ["ctrl", "shift", "esc"]

    def test_hotkey_unpermitted_keys(self):
        tool = KeyboardHotkeyTool()
        assert tool.validate_args({"keys": ["ctrl", "unknown_key_name"]}) is False
        res = tool.execute(keys=["ctrl", "unknown_key_name"])
        assert res.success is False
        assert "not permitted" in res.error

    def test_hotkey_max_keys_limit(self):
        tool = KeyboardHotkeyTool()
        too_many = ["ctrl", "alt", "shift", "win", "f1", "f2"]
        assert tool.validate_args({"keys": too_many}) is False
        res = tool.execute(keys=too_many)
        assert res.success is False
        assert "not contain more than 5 keys" in res.error
