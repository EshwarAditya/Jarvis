from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from app.tools.interface import ToolInterface, ToolPermission, ToolResult
from app.tools.take_screenshot import _capture_screen_base64
from app.vision.processor import (
    get_observation_cache,
    get_vision_manager,
    get_vision_provider,
    validate_base64_image,
)

logger = logging.getLogger("titan.tools.verify_action")

DEFAULT_VERIFY_MIN_CONFIDENCE = 0.60

VERIFY_ACTION_SYSTEM_PROMPT = (
    "You are a visual action verification assistant for TITAN desktop automation.\n"
    "Given a screenshot taken immediately after a desktop computer action, determine whether the expected visual change or outcome occurred.\n"
    "Respond ONLY with valid JSON matching this schema:\n"
    "{\n"
    '  "verified": true,\n'
    '  "expected": "description of the expected visual outcome",\n'
    '  "observed": "what is actually visible on screen that proves or disproves the outcome",\n'
    '  "confidence": 0.95,\n'
    '  "explanation": "concise explanation of whether the expected outcome succeeded or failed"\n'
    "}\n"
    "RULES:\n"
    "1. If the expected outcome is clearly visible (e.g. Settings window opened, text appeared, file is focused/open), set 'verified': true.\n"
    "2. If the expected outcome did NOT occur or is missing, set 'verified': false.\n"
    "3. Do not assume or hallucinate success. Report only what is visually evident in the screenshot."
)


class VisualVerificationResult(BaseModel):
    """Structured result of visual action verification."""
    verified: bool = Field(description="Whether the expected visual outcome was verified")
    expected: str = Field(default="", description="The expected visual outcome")
    observed: str = Field(default="", description="What was observed on screen")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Verification confidence score")
    explanation: str = Field(default="", description="Explanation of verification result")
    error: Optional[str] = Field(default=None, description="Error details if verification failed")

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def parse_verify_response(
    raw_content: str,
    expected_outcome: str,
    min_confidence: float = DEFAULT_VERIFY_MIN_CONFIDENCE,
) -> VisualVerificationResult:
    """Parse and validate vision model verification JSON."""
    if not isinstance(raw_content, str) or not raw_content.strip():
        return VisualVerificationResult(
            verified=False,
            expected=expected_outcome,
            error="Vision model returned empty response.",
            explanation=f"Visual verification could not confirm '{expected_outcome}'.",
        )

    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    # Extract outermost JSON if surrounded by text
    if not cleaned.startswith("{") and "{" in cleaned and "}" in cleaned:
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            cleaned = cleaned[start_idx : end_idx + 1]

    try:
        data = json.loads(cleaned)
    except Exception as exc:
        logger.warning("Failed to parse JSON verification response: %s", exc)
        # Fallback: check keywords if model output text directly
        low = cleaned.lower()
        if "verified" in low and ("true" in low or "success" in low or "visible" in low):
            return VisualVerificationResult(
                verified=True,
                expected=expected_outcome,
                observed=cleaned,
                confidence=0.75,
                explanation=cleaned,
            )
        return VisualVerificationResult(
            verified=False,
            expected=expected_outcome,
            observed=cleaned,
            confidence=0.0,
            error="Could not parse structured verification result.",
            explanation=f"Could not verify '{expected_outcome}'.",
        )

    verified = bool(data.get("verified", False))
    expected = str(data.get("expected") or expected_outcome).strip()
    observed = str(data.get("observed") or "").strip()
    explanation = str(data.get("explanation") or "").strip()

    try:
        confidence = float(data.get("confidence", 0.0))
    except (ValueError, TypeError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    if confidence < min_confidence:
        return VisualVerificationResult(
            verified=False,
            expected=expected,
            observed=observed,
            confidence=confidence,
            explanation=explanation or f"Verification confidence ({confidence:.0%}) was too low to confirm '{expected}'.",
            error=f"Confidence {confidence:.2f} below required threshold {min_confidence:.2f}.",
        )

    return VisualVerificationResult(
        verified=verified,
        expected=expected,
        observed=observed,
        confidence=confidence,
        explanation=explanation or (f"Verified: {observed}" if verified else f"Expected '{expected}' was not observed."),
    )


async def verify_screen_outcome(
    expected_outcome: str,
    base64_data: Optional[str] = None,
    min_confidence: float = DEFAULT_VERIFY_MIN_CONFIDENCE,
) -> VisualVerificationResult:
    """Capture updated screen and verify whether the expected outcome is visible."""
    exp_clean = expected_outcome.strip()
    if not exp_clean:
        return VisualVerificationResult(
            verified=False,
            expected="",
            error="Expected outcome description cannot be empty.",
        )

    # 1. Capture screen if not provided
    if base64_data is None:
        # Invalidate old cache to ensure fresh visual observation
        get_observation_cache().invalidate()
        success, b64_img, s_width, s_height, err = _capture_screen_base64()
        if not success or not b64_img:
            return VisualVerificationResult(
                verified=False,
                expected=exp_clean,
                error=err or "Unable to capture updated screen for verification.",
            )
    else:
        b64_img = base64_data

    # 2. Get vision provider
    provider = get_vision_provider()
    if provider is None:
        manager = get_vision_manager()
        if not manager.is_available():
            return VisualVerificationResult(
                verified=False,
                expected=exp_clean,
                error="Vision analysis is unavailable (no vision provider configured).",
            )
        provider = manager.provider

    # 3. Prompt vision provider
    prompt = (
        f"{VERIFY_ACTION_SYSTEM_PROMPT}\n\n"
        f"EXPECTED OUTCOME TO VERIFY: \"{exp_clean}\""
    )

    try:
        result = await provider.analyze_image(b64_img, prompt=prompt)
        parsed = parse_verify_response(
            result.summary,
            expected_outcome=exp_clean,
            min_confidence=min_confidence,
        )
        return parsed
    except Exception as exc:
        logger.warning("Verification analysis failed: %s", exc)
        return VisualVerificationResult(
            verified=False,
            expected=exp_clean,
            error=f"Verification failed: {exc}",
        )


class VerifyActionTool(ToolInterface):
    """Safely verify that a desktop action produced the expected visual outcome."""

    @property
    def name(self) -> str:
        return "verify_action"

    @property
    def description(self) -> str:
        return (
            "Visually verify that an action produced the expected on-screen result "
            "(e.g., verifying an application window opened, interface appeared, or text was entered). "
            "Captures the updated screen, analyzes it with the vision provider, and returns whether "
            "the outcome succeeded or failed. Use when verification is meaningful or critical."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["expected"],
            "properties": {
                "expected": {
                    "type": "string",
                    "description": "The expected visual change or outcome to verify (e.g. 'Settings window appears', 'Chrome is open', 'Python is typed in the search box')",
                },
                "min_confidence": {
                    "type": "number",
                    "description": f"Minimum confidence threshold (0.0 to 1.0, default {DEFAULT_VERIFY_MIN_CONFIDENCE})",
                },
                "image_data": {
                    "type": "string",
                    "description": "Optional base64 encoded image to verify against",
                },
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        expected = args.get("expected")
        if not isinstance(expected, str) or not expected.strip():
            return False
        min_c = args.get("min_confidence")
        if min_c is not None:
            if not isinstance(min_c, (int, float)) or min_c < 0.0 or min_c > 1.0:
                return False
        img = args.get("image_data")
        if img is not None:
            if not isinstance(img, str) or not img.strip():
                return False
            valid, _, _ = validate_base64_image(img)
            if not valid:
                return False
        return True

    def execute(self, **kwargs) -> ToolResult:
        expected = str(kwargs.get("expected", "")).strip()
        if not expected:
            return ToolResult(success=False, tool=self.name, error="Expected outcome cannot be empty.")

        min_confidence = kwargs.get("min_confidence", DEFAULT_VERIFY_MIN_CONFIDENCE)
        try:
            min_confidence = float(min_confidence)
        except (ValueError, TypeError):
            min_confidence = DEFAULT_VERIFY_MIN_CONFIDENCE

        raw_img = kwargs.get("image_data")
        cleaned_b64 = None
        if raw_img:
            valid, cleaned_b64, err = validate_base64_image(raw_img)
            if not valid:
                return ToolResult(success=False, tool=self.name, error=err or "Invalid image data.")

        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            if loop is not None and loop.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    res: VisualVerificationResult = executor.submit(
                        lambda: asyncio.run(
                            verify_screen_outcome(
                                expected_outcome=expected,
                                base64_data=cleaned_b64,
                                min_confidence=min_confidence,
                            )
                        )
                    ).result(timeout=35.0)
            else:
                res = asyncio.run(
                    verify_screen_outcome(
                        expected_outcome=expected,
                        base64_data=cleaned_b64,
                        min_confidence=min_confidence,
                    )
                )
        except Exception as exc:
            logger.warning("VerifyActionTool execution failed: %s", exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Verification failed: {exc}",
            )

        if not res.verified:
            return ToolResult(
                success=False,
                tool=self.name,
                data=res.to_dict(),
                error=res.explanation or f"Visual verification failed: '{expected}' was not observed.",
            )

        return ToolResult(
            success=True,
            tool=self.name,
            data=res.to_dict(),
        )
