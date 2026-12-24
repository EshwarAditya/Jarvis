from app.core.config import Settings
from app.providers.base import AIProvider, ProviderNotConfigured
from app.providers.openrouter import OpenRouterProvider


def create_provider(settings: Settings) -> AIProvider:
    provider_name = settings.ai_provider.strip().lower()
    if provider_name != "openrouter":
        raise ProviderNotConfigured(
            f"Unknown AI provider '{settings.ai_provider}'. Available providers: openrouter"
        )
    api_key = settings.openrouter_api_key.get_secret_value() if settings.openrouter_api_key else ""
    if not api_key.strip():
        raise ProviderNotConfigured(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return OpenRouterProvider(
        api_key=api_key,
        base_url=settings.openrouter_base_url,
        timeout=settings.request_timeout_seconds,
        fallback_models=settings.openrouter_fallback_list,
        max_attempts=settings.openrouter_max_model_attempts,
    )
