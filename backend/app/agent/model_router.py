import json
import logging
from pathlib import Path

from app.core.config import Settings
from app.providers.base import AIProvider, ProviderNotConfigured

logger = logging.getLogger(__name__)


class ModelRouter:
    def __init__(
        self,
        settings: Settings,
        models_catalog: dict,
        provider: AIProvider | None,
    ) -> None:
        self._settings = settings
        self._catalog = models_catalog
        self._provider = provider

    def get_provider(self) -> AIProvider:
        if self._provider is None:
            raise ProviderNotConfigured(
                "AI provider is unavailable. Set OPENROUTER_API_KEY and restart the backend."
            )
        return self._provider

    def resolve_model(self, override: str | None = None) -> str:
        model = (override or "").strip()
        model = model or self._settings.openrouter_model.strip()
        model = model or str(self._catalog.get("default_model", "")).strip()
        if not model:
            raise ProviderNotConfigured(
                "No chat model configured. Set OPENROUTER_MODEL or default_model in config/models.json."
            )
        return model


def load_models_catalog(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        logger.warning("Models catalog not found at %s", path)
    except json.JSONDecodeError as exc:
        logger.warning("Models catalog at %s is invalid: %s", path, exc)
    return {}
