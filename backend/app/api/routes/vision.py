from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.vision.processor import (
    VisionResult,
    get_vision_provider,
    validate_base64_image,
)

router = APIRouter(tags=["vision"])


class VisionAnalyzeRequest(BaseModel):
    image_data: str = Field(description="Base64-encoded image or data URI")
    prompt: str = Field(default="", description="Optional prompt or focus area for analysis")


@router.post("/vision/analyze", response_model=VisionResult)
async def analyze_vision(payload: VisionAnalyzeRequest, request: Request) -> VisionResult:
    is_valid, cleaned_data, err = validate_base64_image(payload.image_data)
    if not is_valid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=err or "Invalid image data provided.",
        )

    provider = get_vision_provider()
    if provider is None:
        return VisionResult(
            success=False,
            error="Vision analysis is currently unavailable (no vision provider configured).",
        )

    try:
        result = await provider.analyze_image(cleaned_data, payload.prompt)
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process image.",
        ) from exc
