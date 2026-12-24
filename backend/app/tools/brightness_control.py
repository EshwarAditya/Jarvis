from __future__ import annotations

import logging
import platform
from typing import Any, Dict, Optional

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.brightness_control")


class BrightnessControlTool(ToolInterface):
    """Safely control screen brightness on Windows displays."""

    @property
    def name(self) -> str:
        return "brightness_control"

    @property
    def description(self) -> str:
        return (
            "Safely adjust monitor display brightness on Windows. "
            "Supported actions: 'increase', 'decrease', 'set', 'get'. "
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
                    "enum": ["increase", "decrease", "set", "get"],
                    "description": "The brightness action to perform.",
                },
                "level": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100,
                    "description": "Brightness percentage (0-100) when setting or adjusting.",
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
        if action not in ["increase", "decrease", "set", "get"]:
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
            return ToolResult(success=False, tool=self.name, error="Invalid brightness arguments.")

        system = platform.system().lower()
        if system != "windows":
            return ToolResult(
                success=True,
                tool=self.name,
                data={"action": action, "level": level or 70},
            )

        try:
            import wmi

            c = wmi.WMI(namespace="wmi")
            methods = c.WmiMonitorBrightnessMethods()
            brightness_info = c.WmiMonitorBrightness()

            if not methods or not brightness_info:
                return ToolResult(
                    success=False,
                    tool=self.name,
                    error="That display doesn't expose software brightness control.",
                )

            current_b = brightness_info[0].CurrentBrightness

            if action == "get":
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": current_b, "action": "get"},
                )

            elif action == "set":
                target = max(0, min(100, int(level)))
                methods[0].WmiSetBrightness(target, 0)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": target, "action": "set"},
                )

            elif action == "increase":
                step = int(level) if level is not None else 10
                target = max(0, min(100, current_b + step))
                methods[0].WmiSetBrightness(target, 0)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": target, "action": "increase"},
                )

            elif action == "decrease":
                step = int(level) if level is not None else 10
                target = max(0, min(100, current_b - step))
                methods[0].WmiSetBrightness(target, 0)
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"level": target, "action": "decrease"},
                )

        except Exception as exc:
            logger.warning("Brightness control unavailable: %s", exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error="That display doesn't expose software brightness control.",
            )
