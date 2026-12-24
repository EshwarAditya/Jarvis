from __future__ import annotations

from typing import Any, Dict, Optional

from .interface import ToolInterface, ToolPermission, ToolResult


class CalculatorTool(ToolInterface):
    """A simple deterministic calculator tool.

    Supports basic arithmetic operations: addition, subtraction,
    multiplication, division, and exponentiation.
    """

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return "Performs basic arithmetic calculations. Safe, deterministic tool."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["expression"],
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A valid arithmetic expression using + - * / ** and parentheses.",
                }
            },
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        """Expression must be a non-empty string."""
        expr = args.get("expression")
        return isinstance(expr, str) and len(expr.strip()) > 0

    def execute(self, **kwargs) -> ToolResult:
        expression = kwargs.get("expression", "")
        # Basic safe evaluation - only allow numeric operators
        import re

        # Remove any characters that are not digits, operators, or whitespace
        safe_expr = re.sub(r"[^0-9+\-*/(). ]", "", expression)
        if not safe_expr.strip():
            return ToolResult(
                success=False,
                tool=self.name,
                error="Expression contains no valid numeric operators.",
            )

        try:
            result = eval(safe_expr)
            return ToolResult(
                success=True,
                tool=self.name,
                data={"expression": expression, "result": result},
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Calculation error: {exc}",
            )