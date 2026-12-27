from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional
import httpx

from app.vision.processor import (
    BoundingBox,
    UIElement,
    VisionProvider,
    VisionResult,
)

logger = logging.getLogger("titan.vision.openrouter")

VISION_SYSTEM_PROMPT = (
    "You are a computer vision analyzer for TITAN personal AI assistant. "
    "Analyze the provided desktop screenshot/image and return a clean JSON object.\n"
    "In the 'summary' field, provide a natural, direct, voice-friendly response that accurately describes "
    "what is visible on screen and directly answers the user's question (e.g. what is on screen, explaining "
    "an error, reading text, or explaining visible code).\n"
    "Respond ONLY with valid JSON matching this schema:\n"
    "{\n"
    '  "summary": "Direct, voice-friendly answer describing the visible screen and answering the user\'s prompt",\n'
    '  "elements": [\n'
    '    {"type": "button|input_field|window|text|icon", "label": "Text or label on element", "box": {"x": 0, "y": 0, "width": 100, "height": 30}}\n'
    "  ],\n"
    '  "extracted_text": ["Line 1", "Line 2"]\n'
    "}\n"
    "Never generate executable code or fake actions. Only describe and answer what is visually present."
)


class OpenRouterVisionProvider(VisionProvider):
    """OpenRouter multimodal vision provider."""

    def __init__(
        self,
        api_key: str,
        model: str = "dots-studio/dots-3-note-preview:free",
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 35.0,
        fallback_models: Optional[List[str]] = None,
    ):
        self._api_key = api_key
        self._model = model
        self._fallback_models: List[str] = list(fallback_models or [])
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/TITAN",
                    "X-Title": "TITAN Vision",
                },
            )
        return self._client

    @property
    def name(self) -> str:
        return f"openrouter_vision({self._model})"

    async def analyze_image(self, base64_data: str, prompt: str = "") -> VisionResult:
        user_prompt = prompt.strip() or "Describe the visible UI elements and text in this screenshot."
        image_url = f"data:image/png;base64,{base64_data}"

        messages = [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]

        attempts: List[str] = []
        for m in [self._model, *self._fallback_models]:
            cleaned = (m or "").strip()
            if cleaned and cleaned not in attempts:
                attempts.append(cleaned)

        last_error = "Vision analysis failed."
        client = self._get_client()
        for attempt_model in attempts:
            payload = {
                "model": attempt_model,
                "messages": messages,
                "temperature": 0.1,
            }
            try:
                resp = await client.post("/chat/completions", json=payload)
                if resp.status_code == 401:
                    logger.warning("OpenRouter vision API returned HTTP 401 (invalid API key).")
                    return VisionResult(
                        success=False,
                        error="Vision provider rejected the API key (HTTP 401). Update OPENROUTER_API_KEY in .env.",
                    )
                if resp.status_code in (404, 408, 429, 500, 502, 503, 504):
                    logger.warning("OpenRouter vision model %s returned HTTP %s; trying fallback if available.", attempt_model, resp.status_code)
                    last_error = f"Vision provider returned error status {resp.status_code}."
                    continue
                if resp.status_code != 200:
                    logger.warning("OpenRouter vision API returned HTTP %s: %s", resp.status_code, resp.text)
                    return VisionResult(
                        success=False,
                        error=f"Vision provider returned error status {resp.status_code}.",
                    )

                data = resp.json()
                choices = data.get("choices", [])
                if not choices:
                    last_error = "Vision provider returned empty choices."
                    continue

                content = choices[0].get("message", {}).get("content", "").strip()
                return self._parse_vision_json(content)
            except Exception as exc:
                logger.warning("OpenRouter vision model %s failed: %s", attempt_model, exc)
                last_error = "Vision analysis failed."

        return VisionResult(success=False, error=last_error)

    def _parse_vision_json(self, content: str) -> VisionResult:
        # Strip markdown fences if present
        cleaned = content
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            d = json.loads(cleaned)
            summary = str(d.get("summary", "")).strip()
            raw_elements = d.get("elements", [])
            elements: List[UIElement] = []
            for item in raw_elements:
                if isinstance(item, dict):
                    b = item.get("box")
                    box = None
                    if isinstance(b, dict):
                        box = BoundingBox(
                            x=int(b.get("x", 0)),
                            y=int(b.get("y", 0)),
                            width=int(b.get("width", 0)),
                            height=int(b.get("height", 0)),
                        )
                    elements.append(
                        UIElement(
                            type=str(item.get("type", "element")),
                            label=str(item.get("label", "")),
                            box=box,
                            confidence=float(item.get("confidence", 1.0)),
                        )
                    )
            extracted_text = [str(t) for t in d.get("extracted_text", []) if str(t).strip()]
            return VisionResult(
                success=True,
                summary=summary or "Image analyzed successfully.",
                elements=elements,
                extracted_text=extracted_text,
            )
        except Exception:
            return VisionResult(
                success=True,
                summary=content,
                elements=[],
                extracted_text=[],
            )

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            try:
                await self._client.aclose()
            except Exception:
                pass
