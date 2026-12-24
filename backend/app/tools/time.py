from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from .interface import ToolInterface, ToolPermission, ToolResult


class TimeTool(ToolInterface):
    """Provides the current date and time.

    Deterministic at the moment of execution; no external dependencies.
    """

    @property
    def name(self) -> str:
        return "current_time"

    @property
    def description(self) -> str:
        return "Returns the current date and time in ISO 8601 format."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        return True  # No arguments needed

    def execute(self, **kwargs) -> ToolResult:
        now = datetime.now()
        return ToolResult(
            success=True,
            tool=self.name,
            data={
                "datetime": now.isoformat(),
                "formatted": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
            },
        )