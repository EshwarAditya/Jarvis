from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    role: Role
    content: str = Field(min_length=1, max_length=32000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = Field(
        default=None, max_length=128, description="Existing session id; omit to start a new conversation"
    )
    model: str | None = Field(default=None, description="Optional model id override")

    @field_validator("message")
    @classmethod
    def _strip_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class ChatResponse(BaseModel):
    reply: str
    model: str
    provider: str
    conversation_id: str
    created_at: datetime


class ClearConversationResponse(BaseModel):
    cleared: bool
    conversation_id: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    default_model: str | None
    timestamp: datetime
