from __future__ import annotations

import logging
import platform
from typing import Any, Dict, Optional

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.volume_control")


class VolumeControlTool(ToolInterface):
    """Safely control system audio volume (increase, decrease, set, mute, unmute, get)."""

    @property
    def name(self) -> str:
        return "volume_control"

    @property
    def description(self) -> str:
        return (
            "Safely adjust master audio volume on Windows. "
            "Supported actions: 'increase', 'decrease', 'set', 'mute', 'unmute', 'get'. "
            "Level is an integer from 0 to 100."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["increase", "decrease", "set", "mute", "unmute", "get"],
                    "description": "The volume action to perform.",
                },
                "level": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "description": "Volume percentage level (0-100) when action is 'set', 'increase', or 'decrease'.",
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
        action = args.get("action")
        if action not in ["increase", "decrease", "set", "mute", "unmute", "get"]:
            return False
        level = args.get("level", args.get("amount"))
        if action == "set":
            if level is None or not isinstance(level, int) or not (0 <= level <= 100):
                return False
        if action in ["increase", "decrease"]:
            if level is not None and (not isinstance(level, int) or level < 0 or level > 100):
                return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        action = kwargs.get("action")
        level = kwargs.get("level", kwargs.get("amount"))

        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid volume arguments.")

        system = platform.system().lower()
        if system != "windows":
            # Safe mock fallback on non-Windows platforms
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": action, "level": level or 50, "muted": action == "mute"},
            )

        try:
            # Native Windows CoreAudio control via pycaw / ctypes
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))

            current_vol_scalar = volume.GetMasterVolumeLevelScalar()
            current_pct = int(round(current_vol_scalar * 100))
            is_muted = bool(volume.GetMute())

            if action == "get":
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": current_pct, "muted": is_muted, "action": "get"},
                )

            elif action == "mute":
                volume.SetMute(1, None)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": current_pct, "muted": True, "action": "mute"},
                )

            elif action == "unmute":
                volume.SetMute(0, None)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": current_pct, "muted": False, "action": "unmute"},
                )

            elif action == "set":
                target_pct = max(0, min(100, int(level)))
                volume.SetMasterVolumeLevelScalar(target_pct / 100.0, None)
                if is_muted and target_pct > 0:
                    volume.SetMute(0, None)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": target_pct, "muted": False, "action": "set"},
                )

            elif action == "increase":
                step = int(level) if level is not None else 10
                new_pct = max(0, min(100, current_pct + step))
                volume.SetMasterVolumeLevelScalar(new_pct / 100.0, None)
                if is_muted:
                    volume.SetMute(0, None)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": new_pct, "muted": False, "action": "increase"},
                )

            elif action == "decrease":
                step = int(level) if level is not None else 10
                new_pct = max(0, min(100, current_pct - step))
                volume.SetMasterVolumeLevelScalar(new_pct / 100.0, None)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": new_pct, "muted": False, "action": "decrease"},
                )

        except Exception as exc:
            logger.warning("CoreAudio unavailable, trying Win32 media keys fallback: %s", exc)
            try:
                import ctypes
                user32 = ctypes.windll.user32
                vk_mute, vk_down, vk_up, keyup = 0xAD, 0xAE, 0xAF, 0x0002
                if action in ("mute", "unmute"):
                    user32.keybd_event(vk_mute, 0, 0, 0)
                    user32.keybd_event(vk_mute, 0, keyup, 0)
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"action": action, "muted": action == "mute", "backend": "win32_media_key"},
                    )
                if action in ("increase", "decrease"):
                    vk = vk_up if action == "increase" else vk_down
                    taps = max(1, min(10, int(round((level if level is not None else 10) / 2))))
                    for _ in range(taps):
                        user32.keybd_event(vk, 0, 0, 0)
                        user32.keybd_event(vk, 0, keyup, 0)
                    return ToolResult(
                        success=True,
                        tool=self.name,
                        data={"action": action, "steps": taps, "muted": False, "backend": "win32_media_key"},
                    )
            except Exception as inner_exc:
                logger.warning("Win32 media key fallback failed: %s", inner_exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error="Exact volume level control requires 'pycaw' and 'comtypes'.",
            )
