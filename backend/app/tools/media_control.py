from __future__ import annotations

import logging
import platform
from typing import Any, Dict

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.media_control")

# Win32 virtual-key codes for media control (zero external dependencies)
_MEDIA_KEYS_VK = {
    "play_pause": 0xB3,   # VK_MEDIA_PLAY_PAUSE
    "next": 0xB0,         # VK_MEDIA_NEXT_TRACK
    "prev": 0xB1,         # VK_MEDIA_PREV_TRACK
    "stop": 0xB2,         # VK_MEDIA_STOP
    "mute": 0xAD,         # VK_VOLUME_MUTE
    "volume_down": 0xAE,  # VK_VOLUME_DOWN
    "volume_up": 0xAF,    # VK_VOLUME_UP
}
_KEYEVENTF_KEYUP = 0x0002


def _send_vk(vk: int, taps: int = 1) -> bool:
    import ctypes
    user32 = ctypes.windll.user32
    for _ in range(max(1, min(taps, 10))):
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)
    return True


class MediaControlTool(ToolInterface):
    """Control media playback (play/pause, next, previous, stop) and quick volume keys."""

    @property
    def name(self) -> str:
        return "media_control"

    @property
    def description(self) -> str:
        return (
            "Control active media playback or quick audio keys on Windows. "
            "Supported actions: 'play_pause', 'next', 'prev', 'stop', 'mute', 'volume_up', 'volume_down'."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(_MEDIA_KEYS_VK.keys()),
                    "description": "Media action to send.",
                },
                "steps": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "Number of key presses for volume_up/volume_down (default 1).",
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
        action = str(args.get("action", "")).strip().lower()
        if action not in _MEDIA_KEYS_VK:
            return False
        steps = args.get("steps")
        if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or not (1 <= steps <= 10)):
            return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid media_control arguments.")
        action = str(kwargs["action"]).strip().lower()
        steps = int(kwargs.get("steps") or 1)
        if action not in ("volume_up", "volume_down"):
            steps = 1

        if platform.system().lower() != "windows":
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": action, "steps": steps, "simulated": True},
            )
        try:
            _send_vk(_MEDIA_KEYS_VK[action], taps=steps)
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": action, "steps": steps},
            )
        except Exception as exc:
            logger.warning("media_control failed: %s", exc)
            return ToolResult(success=False, tool=self.name, error="Failed to send media control key.")
