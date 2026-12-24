from fastapi import APIRouter, Request

from app.models.schemas import ClearConversationResponse

router = APIRouter(tags=["conversations"])


@router.post("/conversations/{conversation_id}/clear", response_model=ClearConversationResponse)
async def clear_conversation(conversation_id: str, request: Request) -> ClearConversationResponse:
    manager = request.app.state.conversations
    manager.clear(conversation_id)
    return ClearConversationResponse(cleared=True, conversation_id=conversation_id)
