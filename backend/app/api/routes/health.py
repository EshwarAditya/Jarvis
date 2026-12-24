from datetime import datetime, timezone

from fastapi import APIRouter, Request

from app.core.config import get_settings
from app.models.schemas import HealthResponse
from app.providers.base import ProviderNotConfigured

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = get_settings()
    model_router = request.app.state.model_router
    try:
        default_model: str | None = model_router.resolve_model()
    except ProviderNotConfigured:
        default_model = None
    return HealthResponse(
        status="ok",
        service=f"{settings.app_name} backend",
        version=settings.app_version,
        default_model=default_model,
        timestamp=datetime.now(timezone.utc),
    )
