from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.models.schemas import ChatMessage


@dataclass
class ToolCall:
    """Represents a structured tool call requested by the model."""

    name: str
    args: Dict[str, Any]


@dataclass
class GenerateResponse:
    """Standardized response from provider.generate()."""

    content: str
    tool_calls: tuple = ()
    model: str | None = None


AIProviderResponse = GenerateResponse


class ProviderError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ProviderNotConfigured(ProviderError):
    pass


class AIProvider(ABC):
    """Abstract base for all LLM providers.

    Subclasses implement `generate()` which may return text and/or
    structured tool calls.  The AgentCore handles tool execution
    through the ToolManager – the model never executes arbitrary code.
    """

    name: str

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str,
        tools: Optional[list] = None,
    ) -> AIProviderResponse:
        """Send *messages* to the model and return a response.

        *tools* optional parameter allows the caller to declare which
        tools are available; the model may use some, all, or none of them.

        Returns a GenerateResponse containing:
        - content: the text reply (may be empty if only tool calls)
        - tool_calls: tuple of ToolCall objects the model requested
        """
        raise NotImplementedError

    async def aclose(self) -> None:
        return None