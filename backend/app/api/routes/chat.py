from fastapi import APIRouter, HTTPException, Request, status

from app.agent.core import AgentCore
from app.models.schemas import ChatRequest, ChatResponse
from app.providers.base import ProviderError, ProviderNotConfigured

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    agent: AgentCore = request.app.state.agent
    try:
        return await agent.handle_chat(payload)
    except ProviderNotConfigured as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ProviderError as exc:
        status_code = exc.status_code if exc.status_code and exc.status_code in (
            status.HTTP_429_TOO_MANY_REQUESTS,
            status.HTTP_404_NOT_FOUND,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            status.HTTP_504_GATEWAY_TIMEOUT,
        ) else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(status_code, detail=str(exc)) from exc
