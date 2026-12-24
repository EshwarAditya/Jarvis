from __future__ import annotations

import base64
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

logger = logging.getLogger("titan.vision.base")

# Max image payload size: 10MB
MAX_IMAGE_BYTES = 10 * 1024 * 1024


class BoundingBox(BaseModel):
    x: int = Field(description="Top-left X coordinate in pixels")
    y: int = Field(description="Top-left Y coordinate in pixels")
    width: int = Field(description="Width in pixels")
    height: int = Field(description="Height in pixels")


class UIElement(BaseModel):
    type: str = Field(description="Type of element, e.g. 'button', 'input_field', 'window', 'text', 'icon'")
    label: str = Field(default="", description="Visible text label or identifier")
    box: Optional[BoundingBox] = Field(default=None, description="Approximate bounding box")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Detection confidence score")


class ScreenObservation(BaseModel):
    timestamp: str = Field(description="ISO-8601 UTC timestamp of the observation")
    active_window: Optional[str] = Field(default=None, description="Title of currently active / focused foreground window")
    visible_windows: List[str] = Field(default_factory=list, description="List of visible application window titles")
    screen_width: int = Field(default=1920, description="Screen width in pixels")
    screen_height: int = Field(default=1080, description="Screen height in pixels")
    summary: str = Field(default="", description="High-level natural language description of the visual scene")
    elements: List[UIElement] = Field(default_factory=list, description="Detected UI elements with coordinates and confidence")
    extracted_text: List[str] = Field(default_factory=list, description="Text lines visible on screen")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Overall observation confidence score")
    has_image: bool = Field(default=True, description="Whether visual capture was available")
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()

    def get_element_by_label(self, label: str, min_confidence: float = 0.5) -> Optional[UIElement]:
        """Find a detected UI element by label substring with confidence check."""
        target = label.lower().strip()
        for el in self.elements:
            if target in el.label.lower() and el.confidence >= min_confidence and el.box is not None:
                return el
        return None


class ScreenObservationCache:
    """Bounded, short-lived in-memory cache for recent screen observations.

    Invalidated automatically on TTL expiry or whenever a new screenshot / window switch occurs.
    Never persisted to disk or long-term memory.
    """

    def __init__(self, ttl_seconds: float = 15.0):
        self._ttl_seconds = ttl_seconds
        self._cached_obs: Optional[ScreenObservation] = None
        self._cached_time: float = 0.0

    def get(self) -> Optional[ScreenObservation]:
        import time
        if self._cached_obs is not None:
            if time.time() - self._cached_time < self._ttl_seconds:
                return self._cached_obs
            self._cached_obs = None
        return None

    def set(self, obs: ScreenObservation) -> None:
        import time
        self._cached_obs = obs
        self._cached_time = time.time()

    def invalidate(self) -> None:
        self._cached_obs = None
        self._cached_time = 0.0


_GLOBAL_OBSERVATION_CACHE = ScreenObservationCache(ttl_seconds=15.0)


def get_observation_cache() -> ScreenObservationCache:
    return _GLOBAL_OBSERVATION_CACHE


class VisionResult(BaseModel):
    success: bool
    summary: str = Field(default="", description="High-level natural language description of the visual scene")
    elements: List[UIElement] = Field(default_factory=list, description="Detected UI elements")
    extracted_text: List[str] = Field(default_factory=list, description="Text lines visible in the image")
    error: Optional[str] = None
    observation: Optional[ScreenObservation] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def validate_base64_image(data_str: str) -> tuple[bool, str, Optional[str]]:
    """Validate and clean a base64 encoded image string or data URI.
    
    Returns:
        (is_valid, cleaned_base64_data, error_message)
    """
    if not isinstance(data_str, str) or not data_str.strip():
        return False, "", "Image data is empty or not a string."

    s = data_str.strip()
    # Strip data URI header if present (e.g. data:image/png;base64,...)
    if s.startswith("data:image/"):
        header_end = s.find(",")
        if header_end != -1:
            s = s[header_end + 1:].strip()

    # Check base64 format
    try:
        raw_bytes = base64.b64decode(s, validate=True)
    except Exception:
        return False, "", "Invalid base64 encoding."

    if len(raw_bytes) == 0:
        return False, "", "Decoded image data is empty."

    if len(raw_bytes) > MAX_IMAGE_BYTES:
        return False, "", f"Image size exceeds maximum limit of {MAX_IMAGE_BYTES // (1024*1024)}MB."

    return True, s, None


class VisionProvider(ABC):
    """Abstract interface for pluggable vision backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name identifier."""

    @abstractmethod
    async def analyze_image(self, base64_data: str, prompt: str = "") -> VisionResult:
        """Analyze a base64 encoded image and return structured visual metadata."""

    async def describe_scene(self, base64_data: str) -> VisionResult:
        """High-level scene description helper."""
        return await self.analyze_image(base64_data, prompt="Describe what is visible in this image in detail.")

    async def answer_about_image(self, base64_data: str, question: str) -> VisionResult:
        """Visual question answering helper."""
        return await self.analyze_image(base64_data, prompt=question)


class MockVisionProvider(VisionProvider):
    """Mock vision provider for testing and deterministic inspection."""

    def __init__(self, predefined_result: Optional[VisionResult] = None):
        self.predefined_result = predefined_result
        self.analyzed_prompts: List[str] = []

    @property
    def name(self) -> str:
        return "mock_vision"

    async def analyze_image(self, base64_data: str, prompt: str = "") -> VisionResult:
        self.analyzed_prompts.append(prompt)
        if self.predefined_result is not None:
            return self.predefined_result

        return VisionResult(
            success=True,
            summary="A desktop window containing a text editor and save button.",
            elements=[
                UIElement(type="button", label="Save", box=BoundingBox(x=120, y=45, width=60, height=25)),
                UIElement(type="input_field", label="Editor Area", box=BoundingBox(x=20, y=80, width=500, height=400)),
            ],
            extracted_text=["File", "Edit", "View", "Save", "Welcome to TITAN editor"],
        )


class VisionManager:
    """Manager for validating and routing image analysis to the active VisionProvider.

    Encapsulates validation, size limits, error handling, and provider dispatch.
    """

    def __init__(self, provider: Optional[VisionProvider] = None):
        self._provider = provider

    @property
    def provider(self) -> Optional[VisionProvider]:
        return self._provider

    def set_provider(self, provider: Optional[VisionProvider]) -> None:
        self._provider = provider

    def is_available(self) -> bool:
        return self._provider is not None

    async def analyze_image(self, raw_image_data: str, prompt: str = "") -> VisionResult:
        """Validate input and analyze image through the configured provider."""
        is_valid, cleaned_data, err = validate_base64_image(raw_image_data)
        if not is_valid:
            return VisionResult(
                success=False,
                summary="",
                elements=[],
                extracted_text=[],
                error=err or "Invalid image data.",
            )

        if self._provider is None:
            return VisionResult(
                success=False,
                summary="",
                elements=[],
                extracted_text=[],
                error="Vision analysis is currently unavailable (no vision provider configured).",
            )

        try:
            from app.tools.safety import is_sensitive_vision_query, redact_sensitive_data, sanitize_screen_text

            if prompt and is_sensitive_vision_query(prompt):
                logger.warning("Blocked attempt to extract sensitive credentials or payment data via screen vision.")
                return VisionResult(
                    success=False,
                    summary="I cannot extract or store sensitive credentials, passwords, tokens, or payment information from the screen.",
                    elements=[],
                    extracted_text=[],
                    error="Sensitive data extraction is blocked by safety policy.",
                )

            res = await self._provider.analyze_image(cleaned_data, prompt)
            if res and res.success:
                # Sanitize extracted text and summary before returning to prevent storage or logging of secrets
                if res.summary:
                    res.summary = redact_sensitive_data(res.summary)
                if res.extracted_text:
                    res.extracted_text = sanitize_screen_text(res.extracted_text)
                if res.elements:
                    for el in res.elements:
                        if el.label:
                            el.label = redact_sensitive_data(el.label)
            return res
        except Exception as exc:
            logger.warning("Vision provider '%s' failed: %s", self._provider.name, exc)
            return VisionResult(
                success=False,
                summary="",
                elements=[],
                extracted_text=[],
                error="Vision analysis could not be completed.",
            )

    async def describe_scene(self, raw_image_data: str) -> VisionResult:
        return await self.analyze_image(raw_image_data, prompt="Describe what is visible in this image in detail.")

    async def answer_about_image(self, raw_image_data: str, question: str) -> VisionResult:
        return await self.analyze_image(raw_image_data, prompt=question)


_GLOBAL_VISION_MANAGER: VisionManager = VisionManager()


def get_vision_provider() -> Optional[VisionProvider]:
    """Retrieve currently active vision provider."""
    return _GLOBAL_VISION_MANAGER.provider


def set_vision_provider(provider: Optional[VisionProvider]) -> None:
    """Register or replace vision provider."""
    _GLOBAL_VISION_MANAGER.set_provider(provider)


def get_vision_manager() -> VisionManager:
    """Retrieve global VisionManager instance."""
    return _GLOBAL_VISION_MANAGER
