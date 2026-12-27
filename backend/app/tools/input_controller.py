from __future__ import annotations

import logging
import platform
import time
from abc import ABC, abstractmethod
from typing import Optional, Tuple

logger = logging.getLogger("titan.input.controller")

# Safe allowlisted keyboard keys for single key press (e.g. Enter, Esc, Navigation)
SINGLE_PRESS_KEYS_VK = {
    "enter": 0x0D,
    "return": 0x0D,
    "escape": 0x1B,
    "esc": 0x1B,
    "tab": 0x09,
    "backspace": 0x08,
    "space": 0x20,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
}

# Allowlisted keys for hotkeys / shortcuts (including modifiers, navigation, function keys, alphanumerics)
HOTKEY_KEYS_VK = {
    **SINGLE_PRESS_KEYS_VK,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "delete": 0x2E,
    "del": 0x2E,
    "insert": 0x2D,
    # Modifier keys
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "windows": 0x5B,
    # Function keys
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f6": 0x75,
    "f7": 0x76,
    "f8": 0x77,
    "f9": 0x78,
    "f10": 0x79,
    "f11": 0x7A,
    "f12": 0x7B,
    # Alphanumeric keys
    **{chr(c).lower(): c for c in range(ord('A'), ord('Z') + 1)},
    **{str(d): ord(str(d)) for d in range(10)},
}

# Backward compatibility alias
SAFE_KEYS_VK = SINGLE_PRESS_KEYS_VK



class InputBackend(ABC):
    """Abstract interface for desktop input operations."""

    @abstractmethod
    def get_screen_size(self) -> Tuple[int, int]:
        """Return (width, height) in pixels."""

    @abstractmethod
    def get_mouse_position(self) -> Tuple[int, int]:
        """Return current (x, y) cursor position."""

    @abstractmethod
    def mouse_move(self, x: int, y: int) -> bool:
        """Move cursor to (x, y)."""

    @abstractmethod
    def mouse_click(self, button: str = "left", clicks: int = 1) -> bool:
        """Click mouse button ('left', 'right', 'middle') once or twice."""

    @abstractmethod
    def mouse_drag(self, start_x: int, start_y: int, end_x: int, end_y: int, button: str = "left") -> bool:
        """Drag mouse cursor from start coordinates to end coordinates."""

    @abstractmethod
    def mouse_scroll(self, clicks: int) -> bool:
        """Scroll vertical wheel."""

    @abstractmethod
    def type_text(self, text: str) -> bool:
        """Type Unicode text into focused application."""

    @abstractmethod
    def press_key(self, key_name: str) -> bool:
        """Press and release a safe allowlisted key."""

    @abstractmethod
    def hotkey(self, keys: list[str]) -> bool:
        """Press and release a combination of keys simultaneously (e.g. ['ctrl', 'c'])."""


class WindowsCtypesInputBackend(InputBackend):
    """Windows native input backend implemented using Win32 SendInput / mouse_event / keybd_event."""

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self._ctypes = ctypes
        self._wintypes = wintypes
        self._user32 = ctypes.windll.user32
        # Initialize DPI awareness so screen measurements and coordinates are exact physical pixels
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per_Monitor_DPI_Aware
        except Exception:
            try:
                self._user32.SetProcessDPIAware()
            except Exception:
                pass

    def get_screen_size(self) -> Tuple[int, int]:
        w = int(self._user32.GetSystemMetrics(0))  # SM_CXSCREEN
        h = int(self._user32.GetSystemMetrics(1))  # SM_CYSCREEN
        if w <= 0 or h <= 0:
            return (1920, 1080)
        return (w, h)

    def get_mouse_position(self) -> Tuple[int, int]:
        class POINT(self._ctypes.Structure):
            _fields_ = [("x", self._ctypes.c_long), ("y", self._ctypes.c_long)]
        pt = POINT()
        self._user32.GetCursorPos(self._ctypes.byref(pt))
        return (int(pt.x), int(pt.y))

    def mouse_move(self, x: int, y: int) -> bool:
        return bool(self._user32.SetCursorPos(int(x), int(y)))

    def mouse_click(self, button: str = "left", clicks: int = 1) -> bool:
        # mouse_event constants
        MOUSEEVENTF_LEFTDOWN = 0x0002
        MOUSEEVENTF_LEFTUP = 0x0004
        MOUSEEVENTF_RIGHTDOWN = 0x0008
        MOUSEEVENTF_RIGHTUP = 0x0010
        MOUSEEVENTF_MIDDLEDOWN = 0x0020
        MOUSEEVENTF_MIDDLEUP = 0x0040

        btn = button.lower()
        if btn == "left":
            down_flag, up_flag = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP
        elif btn == "right":
            down_flag, up_flag = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        elif btn == "middle":
            down_flag, up_flag = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        else:
            return False

        for _ in range(clicks):
            self._user32.mouse_event(down_flag, 0, 0, 0, 0)
            self._user32.mouse_event(up_flag, 0, 0, 0, 0)
            if clicks > 1:
                time.sleep(0.05)
        return True

    def mouse_drag(self, start_x: int, start_y: int, end_x: int, end_y: int, button: str = "left") -> bool:
        MOUSEEVENTF_LEFTDOWN = 0x0002
        MOUSEEVENTF_LEFTUP = 0x0004
        MOUSEEVENTF_RIGHTDOWN = 0x0008
        MOUSEEVENTF_RIGHTUP = 0x0010

        btn = button.lower()
        if btn == "right":
            down_flag, up_flag = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        else:
            down_flag, up_flag = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

        # Move to start
        self._user32.SetCursorPos(int(start_x), int(start_y))
        time.sleep(0.02)
        # Press button down
        self._user32.mouse_event(down_flag, 0, 0, 0, 0)
        time.sleep(0.05)

        # Smooth drag interpolation in 10 steps
        steps = 10
        for i in range(1, steps + 1):
            curr_x = int(start_x + (end_x - start_x) * (i / steps))
            curr_y = int(start_y + (end_y - start_y) * (i / steps))
            self._user32.SetCursorPos(curr_x, curr_y)
            time.sleep(0.01)

        time.sleep(0.02)
        # Release button up
        self._user32.mouse_event(up_flag, 0, 0, 0, 0)
        return True

    def mouse_scroll(self, clicks: int) -> bool:
        MOUSEEVENTF_WHEEL = 0x0800
        WHEEL_DELTA = 120
        amount = int(clicks * WHEEL_DELTA)
        self._user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, amount, 0)
        return True

    def type_text(self, text: str) -> bool:
        # Send characters via SendInput with KEYEVENTF_UNICODE
        INPUT_KEYBOARD = 1
        KEYEVENTF_UNICODE = 0x0004
        KEYEVENTF_KEYUP = 0x0002

        class KEYBDINPUT(self._ctypes.Structure):
            _fields_ = [
                ("wVk", self._wintypes.WORD),
                ("wScan", self._wintypes.WORD),
                ("dwFlags", self._wintypes.DWORD),
                ("time", self._wintypes.DWORD),
                ("dwExtraInfo", self._ctypes.POINTER(self._ctypes.c_ulong)),
            ]

        class INPUT(self._ctypes.Structure):
            class _INPUT(self._ctypes.Union):
                _fields_ = [("ki", KEYBDINPUT)]
            _anonymous_ = ("_input",)
            _fields_ = [("type", self._wintypes.DWORD), ("_input", _INPUT)]

        for ch in text:
            code = ord(ch)
            # Key down
            inp_down = INPUT(type=INPUT_KEYBOARD)
            inp_down.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=None)
            # Key up
            inp_up = INPUT(type=INPUT_KEYBOARD)
            inp_up.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=None)

            events = (INPUT * 2)(inp_down, inp_up)
            self._user32.SendInput(2, events, self._ctypes.sizeof(INPUT))
            time.sleep(0.01)
        return True

    def press_key(self, key_name: str) -> bool:
        normalized = key_name.lower().strip()
        vk = SAFE_KEYS_VK.get(normalized)
        if vk is None:
            return False
        KEYEVENTF_KEYUP = 0x0002
        self._user32.keybd_event(vk, 0, 0, 0)
        time.sleep(0.02)
        self._user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
        return True

    def hotkey(self, keys: list[str]) -> bool:
        if not keys:
            return False
        vks = [HOTKEY_KEYS_VK.get(k.lower().strip()) for k in keys]
        if any(v is None for v in vks):
            return False

        KEYEVENTF_KEYUP = 0x0002
        # Press keys down in order
        for vk in vks:
            self._user32.keybd_event(vk, 0, 0, 0)
            time.sleep(0.01)

        time.sleep(0.03)

        # Release keys up in reverse order
        for vk in reversed(vks):
            self._user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
            time.sleep(0.01)
        return True


class MockInputBackend(InputBackend):
    """Mock input backend for non-Windows platforms or testing."""

    def __init__(self, screen_size: Tuple[int, int] = (1920, 1080)):
        self.screen_size = screen_size
        self.cursor_pos = (screen_size[0] // 2, screen_size[1] // 2)
        self.actions: list[dict] = []

    def get_screen_size(self) -> Tuple[int, int]:
        return self.screen_size

    def get_mouse_position(self) -> Tuple[int, int]:
        return self.cursor_pos

    def mouse_move(self, x: int, y: int) -> bool:
        self.cursor_pos = (x, y)
        self.actions.append({"action": "mouse_move", "x": x, "y": y})
        return True

    def mouse_click(self, button: str = "left", clicks: int = 1) -> bool:
        self.actions.append({"action": "mouse_click", "button": button, "clicks": clicks, "pos": self.cursor_pos})
        return True

    def mouse_drag(self, start_x: int, start_y: int, end_x: int, end_y: int, button: str = "left") -> bool:
        self.cursor_pos = (end_x, end_y)
        self.actions.append({
            "action": "mouse_drag",
            "start_x": start_x,
            "start_y": start_y,
            "end_x": end_x,
            "end_y": end_y,
            "button": button,
        })
        return True

    def mouse_scroll(self, clicks: int) -> bool:
        self.actions.append({"action": "mouse_scroll", "clicks": clicks})
        return True

    def type_text(self, text: str) -> bool:
        self.actions.append({"action": "type_text", "text": text})
        return True

    def press_key(self, key_name: str) -> bool:
        self.actions.append({"action": "press_key", "key": key_name})
        return True

    def hotkey(self, keys: list[str]) -> bool:
        self.actions.append({"action": "hotkey", "keys": keys})
        return True


_BACKEND_INSTANCE: Optional[InputBackend] = None


def get_input_backend() -> InputBackend:
    """Retrieve the global or platform-appropriate input backend."""
    global _BACKEND_INSTANCE
    if _BACKEND_INSTANCE is None:
        if platform.system().lower() == "windows":
            try:
                _BACKEND_INSTANCE = WindowsCtypesInputBackend()
            except Exception as exc:
                logger.warning("Failed to initialize Windows input backend: %s. Using Mock backend.", exc)
                _BACKEND_INSTANCE = MockInputBackend()
        else:
            _BACKEND_INSTANCE = MockInputBackend()
    return _BACKEND_INSTANCE


def set_input_backend(backend: Optional[InputBackend]) -> None:
    """Override backend instance (e.g. for testing with MockInputBackend)."""
    global _BACKEND_INSTANCE
    _BACKEND_INSTANCE = backend
