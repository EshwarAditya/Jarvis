from __future__ import annotations

from typing import Dict, Optional, Type

from .interface import ToolInterface, ToolResult, ToolPermission


class ToolRegistry:
    """Registry for discovering and retrieving registered tools.

    Responsibilities:
    - Register tools by name
    - Retrieve tools by name
    - Expose tool schemas/metadata
    - Prevent duplicate registrations
    """

    def __init__(self):
        self._tools: Dict[str, Type[ToolInterface]] = {}

    def register(self, tool_cls: Type[ToolInterface]) -> None:
        """Register a tool class.

        Raises ValueError if a tool with the same name is already registered.
        """
        instance = tool_cls()
        name = instance.name
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = tool_cls

    def get(self, name: str) -> Optional[Type[ToolInterface]]:
        """Retrieve a tool class by name, or None if not found."""
        return self._tools.get(name)

    def list_tools(self) -> Dict[str, Type[ToolInterface]]:
        """Return a copy of the registered tools dict."""
        return self._tools.copy()

    def get_schema(self, name: str) -> Optional[Dict[str, Any]]:
        """Get the input schema for a tool by name."""
        cls = self.get(name)
        if cls is None:
            return None
        return cls().input_schema

    def get_permission(self, name: str) -> Optional[ToolPermission]:
        """Get the permission/risk level for a tool by name."""
        cls = self.get(name)
        if cls is None:
            return None
        return cls().permission