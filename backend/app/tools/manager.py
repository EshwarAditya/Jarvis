from __future__ import annotations

from typing import Any, Dict, Optional

from .interface import ToolInterface, ToolPermission, ToolResult
from .registry import ToolRegistry


class ToolManager:
    """Responsible for validating tool calls, executing tools, and returning structured results.

    Workflow:
    1. receives a tool name and arguments from the model
    2. looks up the tool in the registry
    3. validates arguments against the tool's input schema
    4. checks permission/risk level
    5. executes the tool
    6. returns a structured ToolResult
    """

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def validate_and_execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        require_confirmation: bool = False,
    ) -> Optional[ToolResult]:
        """Validate and execute a tool call.

        Args:
            tool_name: The name of the tool to execute.
            args: The arguments to pass to the tool.
            require_confirmation: If True, HIGH-risk tools require explicit user consent.

        Returns:
            ToolResult if successful, or None if the tool/permissions check failed.
        """
        # 1. Look up the tool
        tool_cls = self.registry.get(tool_name)
        if tool_cls is None:
            return ToolResult(
                success=False,
                tool=tool_name,
                error=f"Unknown tool: '{tool_name}'. Available tools: {list(self.registry.list_tools().keys())}",
            )

        tool = tool_cls()

        # 2. Validate arguments schema
        if not tool.validate_args(args):
            return ToolResult(
                success=False,
                tool=tool_name,
                error=f"Invalid arguments for tool '{tool_name}'. "
                      f"Schema: {tool.input_schema}",
            )

        # 3. Check permission level & dynamic action risk evaluation
        from app.tools.safety import evaluate_action_risk

        is_dynamic_high_risk, risk_reason, custom_prompt = evaluate_action_risk(tool_name, args)
        permission = ToolPermission.HIGH if is_dynamic_high_risk else tool.permission

        if permission == ToolPermission.HIGH and require_confirmation:
            # HIGH-risk actions require explicit user confirmation
            # Return structured error indicating confirmation is needed and custom prompt if available
            err_msg = f"Tool '{tool_name}' requires HIGH-risk confirmation: {risk_reason or 'Potentially destructive action'}."
            if custom_prompt:
                err_msg += f" Prompt: {custom_prompt}"
            return ToolResult(
                success=False,
                tool=tool_name,
                error=err_msg,
                data={"requires_confirmation": True, "prompt": custom_prompt, "reason": risk_reason},
            )

        # 4. Execute the tool
        try:
            result: ToolResult = tool.execute(**args)
            return result
        except Exception as exc:
            return ToolResult(
                success=False,
                tool=tool_name,
                error=f"Tool execution failed: {exc}",
            )

    def get_tool_info(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """Return basic info about a tool (name, description, permission, schema)."""
        cls = self.registry.get(tool_name)
        if cls is None:
            return None
        tool = cls()
        return {
            "name": tool.name,
            "description": tool.description,
            "permission": str(tool.permission),
            "input_schema": tool.input_schema,
        }