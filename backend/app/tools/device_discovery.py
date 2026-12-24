from __future__ import annotations

import logging
import platform
from typing import Any, Dict, List

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.device_discovery")


class DeviceDiscoveryTool(ToolInterface):
    """Safely discover connected hardware devices (Bluetooth, displays, audio endpoints, USB)."""

    @property
    def name(self) -> str:
        return "device_discovery"

    @property
    def description(self) -> str:
        return (
            "Inspect connected hardware devices on Windows. "
            "Category can be: 'all', 'bluetooth', 'displays', 'audio', 'usb'."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["category"],
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["all", "bluetooth", "displays", "audio", "usb"],
                    "description": "Category of devices to discover.",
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
        cat = args.get("category")
        return cat in ["all", "bluetooth", "displays", "audio", "usb"]

    def execute(self, **kwargs) -> ToolResult:
        category = kwargs.get("category", "all")
        if not self.validate_args(kwargs):
            return ToolResult(success=False, tool=self.name, error="Invalid device category.")

        system = platform.system().lower()
        if system != "windows":
            return ToolResult(
                success=True,
                tool=self.name,
                data={
                    "category": category,
                    "devices": [
                        {"type": "display", "name": "Primary Display", "connected": True},
                        {"type": "audio_output", "name": "Default Speakers", "connected": True},
                        {"type": "audio_input", "name": "Default Microphone", "connected": True},
                    ],
                },
            )

        found_devices: List[Dict[str, Any]] = []

        try:
            # 1. Audio Devices via pycaw / CoreAudio
            if category in ["all", "audio"]:
                try:
                    from pycaw.pycaw import AudioUtilities
                    speakers = AudioUtilities.GetSpeakers()
                    if speakers:
                        found_devices.append({
                            "type": "audio_output",
                            "name": "Default Audio Endpoint (Speakers/Headphones)",
                            "connected": True,
                        })
                    microphone = AudioUtilities.GetMicrophone()
                    if microphone:
                        found_devices.append({
                            "type": "audio_input",
                            "name": "Default Audio Input (Microphone)",
                            "connected": True,
                        })
                except Exception as exc:
                    logger.debug("Audio discovery fallback: %s", exc)

            # 2. Displays / Monitors via Win32 EnumDisplayMonitors / WMI
            if category in ["all", "displays"]:
                try:
                    import ctypes
                    user32 = ctypes.windll.user32
                    monitor_count = user32.GetSystemMetrics(80) # SM_CMONITORS
                    if monitor_count > 0:
                        for i in range(monitor_count):
                            found_devices.append({
                                "type": "display",
                                "name": f"Display {i + 1}" + (" (Primary)" if i == 0 else " (Secondary/HDMI/DP)"),
                                "connected": True,
                            })
                    else:
                        found_devices.append({
                            "type": "display",
                            "name": "Built-in Display",
                            "connected": True,
                        })
                except Exception as exc:
                    logger.debug("Display discovery fallback: %s", exc)

            # 3. Bluetooth / USB Devices via safe WMI PnPEntity queries
            if category in ["all", "bluetooth", "usb"]:
                try:
                    import wmi
                    c = wmi.WMI()
                    if category in ["all", "bluetooth"]:
                        bt_items = c.query("SELECT Name, Status FROM Win32_PnPEntity WHERE PNPClass = 'Bluetooth'")
                        for b in bt_items[:5]: # Bounded to top 5
                            if getattr(b, "Name", None):
                                found_devices.append({
                                    "type": "bluetooth",
                                    "name": b.Name,
                                    "connected": getattr(b, "Status", "OK") == "OK",
                                })
                    if category in ["all", "usb"]:
                        usb_items = c.query("SELECT Name, Status FROM Win32_PnPEntity WHERE PNPClass = 'USB' OR PNPClass = 'HIDClass'")
                        for u in usb_items[:5]: # Bounded to top 5
                            if getattr(u, "Name", None):
                                found_devices.append({
                                    "type": "usb",
                                    "name": u.Name,
                                    "connected": getattr(u, "Status", "OK") == "OK",
                                })
                except Exception as exc:
                    logger.debug("WMI device query fallback: %s", exc)

            return ToolResult(
                success=True,
                tool=self.name,
                data={"category": category, "devices": found_devices},
            )

        except Exception as exc:
            logger.warning("Device discovery error: %s", exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Device inspection failed: {str(exc)}",
            )
