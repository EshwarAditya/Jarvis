from __future__ import annotations

import webbrowser
from typing import Any, Dict
from urllib.parse import quote_plus

from .interface import ToolInterface, ToolPermission, ToolResult


class SearchWebTool(ToolInterface):
    """Search the web using the default browser (Google)."""

    @property
    def name(self) -> str:
        return "search_web"

    @property
    def description(self) -> str:
        return (
            "Search the web using the user's default browser. "
            "Use for requests like 'Search the web for Python tutorials'. "
            "Opens a Google search for the given query."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query, e.g. 'Python tutorials'",
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        q = args.get("query")
        return isinstance(q, str) and len(q.strip()) > 0 and len(q.strip()) <= 500

    def execute(self, **kwargs) -> ToolResult:
        query = kwargs.get("query", "")
        if not isinstance(query, str):
            return ToolResult(success=False, tool=self.name, error="Invalid query type.")
        query = query.strip()
        if not query:
            return ToolResult(success=False, tool=self.name, error="Search query cannot be empty.")
        if len(query) > 500:
            return ToolResult(success=False, tool=self.name, error="Search query too long.")

        # Build safe Google search URL with encoded query — no shell execution
        encoded = quote_plus(query)
        url = f"https://www.google.com/search?q={encoded}"

        try:
            opened = webbrowser.open(url, new=2)
            return ToolResult(
                success=True,
                tool=self.name,
                data={"query": query, "url": url, "opened": bool(opened)},
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Failed to search for '{query}': {exc}",
            )
