from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class ToolResult:
    """Standardized result format for all tool executions."""

    def __init__(
        self,
        success: bool,
        tool: str,
        data: Optional[Any] = None,
        error: Optional[str] = None,
    ):
        self.success = success
        self.tool = tool
        self.data = data
        self.error = error

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "tool": self.tool,
            "data": self.data,
            "error": self.error,
        }


class ToolPermission:
    """Risk classification for a tool."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    def __str__(self):
        return self.value


class ToolInterface(ABC):
    """Standard interface that all tools must implement.

    Subclasses should define:
    - name: str - unique identifier
    - description: str - human-readable description
    - input_schema: dict - JSON-schema-like validation schema
    - permission: ToolPermission - risk level
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique tool name."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description."""

    @property
    @abstractmethod
    def input_schema(self) -> Dict[str, Any]:
        """JSON-schema-like validation schema for arguments."""

    @property
    @abstractmethod
    def permission(self) -> ToolPermission:
        """Risk classification."""

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """Execute the tool with validated arguments.
        
        Returns a ToolResult with success/data or error.
        """

    def validate_args(self, args: Dict[str, Any]) -> bool:
        """Basic validation hook. Override if custom schema validation is needed."""
        return True