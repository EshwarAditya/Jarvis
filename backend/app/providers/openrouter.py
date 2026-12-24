import asyncio
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

import re

logger = logging.getLogger("titan.openrouter")

from app.models.schemas import ChatMessage
from app.providers.base import AIProvider, AIProviderResponse, GenerateResponse, ProviderError, ToolCall


def _is_free_model(model_name: str) -> bool:
    """Check if model is a free tier model."""
    cleaned = (model_name or "").strip().lower()
    return cleaned.endswith(":free") or cleaned == "openrouter/free" or "/free" in cleaned or ":free" in cleaned


def _is_daily_free_quota_error(
    status_code: int,
    body_text: str,
    headers: Optional[httpx.Headers] = None,
) -> bool:
    """Check if error indicates OpenRouter account-level daily free quota exhaustion."""
    if status_code != 429:
        return False
    lower = (body_text or "").lower()
    if (
        "free-models-per-day" in lower
        or "openrouter_free_tier_daily" in lower
        or ("free-model" in lower and ("day" in lower or "daily" in lower or "quota" in lower))
        or ("free" in lower and ("quota" in lower or "daily" in lower) and "limit" in lower)
        or ("limit" in lower and "reset" in lower and "free" in lower)
    ):
        return True

    # Check headers for rate limit remaining 0 on free models
    if headers:
        rem = headers.get("x-ratelimit-remaining") or headers.get("x-ratelimit-remaining-requests")
        if rem is not None and str(rem).strip() in ("0", "0.0"):
            limit_type = headers.get("x-ratelimit-limit-type", "").lower()
            if "free" in limit_type or "day" in limit_type or "daily" in limit_type or "free" in lower:
                return True

    return False


@dataclass
class OpenRouterTool:
    """Tool definition compatible with OpenRouter's API."""

    name: str
    description: str
    parameters: Dict[str, Any]


class OpenRouterProvider(AIProvider):
    name = "openrouter"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float,
        fallback_models: Optional[List[str]] = None,
        max_attempts: int = 3,
    ) -> None:
        self._timeout = timeout
        # Separate timeouts: connect 10s, read 30s (gap between bytes), write/pool 10s,
        # overall capped to timeout (default 60) but we also enforce overall via asyncio.wait_for
        # to prevent slow trickle streaming (e.g. nvidia free stall) from hanging indefinitely.
        try:
            self._timeout_config = httpx.Timeout(
                timeout,
                connect=min(10.0, timeout),
                read=min(30.0, timeout),
                write=min(10.0, timeout),
                pool=min(10.0, timeout),
            )
        except Exception:
            self._timeout_config = httpx.Timeout(timeout)
        # Overall request bound — must be less than frontend/client wait to ensure
        # clean error is returned before client gives up. Cap at 35s when config is 60.
        self._overall_timeout = min(timeout, 35.0) if timeout > 15 else timeout
        self._fallback_models: List[str] = list(fallback_models or [])
        self._max_attempts: int = max(1, int(max_attempts))
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=self._timeout_config,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:5173",
                "X-Title": "TITAN",
            },
        )

    def _build_attempt_list(self, requested_model: str) -> List[str]:
        """Build deduplicated attempt list: primary + fallbacks capped to max_attempts."""
        primary = (requested_model or "").strip().strip('"').strip("'")
        # Preserve order, dedupe
        seen: set[str] = set()
        result: List[str] = []
        candidates: List[str] = []
        if primary:
            candidates.append(primary)
        for fb in self._fallback_models:
            fb_clean = (fb or "").strip().strip('"').strip("'")
            if fb_clean:
                candidates.append(fb_clean)
        for m in candidates:
            if m in seen:
                continue
            seen.add(m)
            result.append(m)
            if len(result) >= self._max_attempts:
                break
        return result

    def _is_retryable(self, status_code: int, body_text: str, exc: Optional[Exception] = None) -> bool:
        """Determine if error is retryable for fallback."""
        if exc is not None:
            # Timeout and network errors are retryable
            if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException, httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout)):
                return True
            if isinstance(exc, httpx.HTTPError):
                return True
        if status_code in (404, 408, 429, 502, 503, 504):
            return True
        if status_code == 400 and "No endpoints found" in body_text:
            return True
        if "No endpoints found" in body_text:
            return True
        if "rate limit" in body_text.lower():
            return True
        if "temporarily" in body_text.lower() and "rate-limited" in body_text.lower():
            return True
        return False

    async def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str,
        tools: Optional[Any] = None,
    ) -> GenerateResponse:
        # Build normalized tools payload once (same for all attempts)
        base_payload: Dict[str, Any] = {"model": model, "messages": [item.model_dump() for item in messages]}
        # We will rebuild payload per attempt with correct model, but tools stay same
        payload_tools: List[Dict[str, Any]] = []
        if tools:
            if isinstance(tools, dict):
                tool_iter = list(tools.values())
            else:
                try:
                    tool_iter = list(tools)
                except TypeError:
                    tool_iter = [tools]
            for t in tool_iter:
                try:
                    if isinstance(t, type):
                        inst = t()
                        payload_tools.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": inst.name,
                                    "description": inst.description,
                                    "parameters": inst.input_schema,
                                },
                            }
                        )
                    elif hasattr(t, "name") and hasattr(t, "description") and hasattr(t, "parameters"):
                        payload_tools.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": t.name,  # type: ignore[attr-defined]
                                    "description": t.description,  # type: ignore[attr-defined]
                                    "parameters": t.parameters,  # type: ignore[attr-defined]
                                },
                            }
                        )
                    elif hasattr(t, "name") and hasattr(t, "description") and hasattr(t, "input_schema"):
                        payload_tools.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": t.name,  # type: ignore[attr-defined]
                                    "description": t.description,  # type: ignore[attr-defined]
                                    "parameters": t.input_schema,  # type: ignore[attr-defined]
                                },
                            }
                        )
                    elif isinstance(t, dict) and "function" in t:
                        payload_tools.append(t)
                    elif isinstance(t, dict) and "name" in t:
                        payload_tools.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": t["name"],
                                    "description": t.get("description", ""),
                                    "parameters": t.get("parameters", t.get("input_schema", {})),
                                },
                            }
                        )
                    elif isinstance(t, str):
                        continue
                    else:
                        payload_tools.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": getattr(t, "name", str(t)),
                                    "description": getattr(t, "description", ""),
                                    "parameters": getattr(t, "parameters", getattr(t, "input_schema", {})),
                                },
                            }
                        )
                except Exception:
                    continue

        # Build attempt list
        attempt_models = self._build_attempt_list(model)
        if not attempt_models:
            attempt_models = [model]

        last_error: Optional[ProviderError] = None
        idx = 0
        while idx < len(attempt_models):
            attempt_model = attempt_models[idx]
            attempt_num = idx + 1
            total = len(attempt_models)
            logger.info("OpenRouter attempt %s/%s using model=%s", attempt_num, total, attempt_model)
            # Build payload for this attempt
            payload: Dict[str, Any] = {"model": attempt_model, "messages": [item.model_dump() for item in messages]}
            if payload_tools:
                payload["tools"] = payload_tools
                payload["tool_choice"] = "auto"

            try:
                response = await asyncio.wait_for(
                    self._client.post("/chat/completions", json=payload),
                    timeout=self._overall_timeout,
                )
            except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                exc_name = type(exc).__name__
                logger.error(
                    "OpenRouter timeout: model=%s timeout_config=%s overall=%ss error=%s",
                    attempt_model,
                    str(self._timeout_config),
                    self._overall_timeout,
                    exc_name,
                )
                # Retry if not last attempt
                if idx + 1 < len(attempt_models):
                    next_model = attempt_models[idx + 1]
                    logger.warning(
                        "Model %s failed with timeout (%s); trying fallback %s",
                        attempt_model,
                        exc_name,
                        next_model,
                    )
                    last_error = ProviderError(
                        f"OpenRouter request timed out for model '{attempt_model}' (connect 10s, read 30s, overall {self._overall_timeout:g}s). The free endpoint is slow or stalled — please retry shortly.",
                        status_code=504,
                    )
                    idx += 1
                    continue
                raise ProviderError(
                    f"OpenRouter request timed out for model '{attempt_model}' (connect 10s, read 30s, overall {self._overall_timeout:g}s). The free endpoint is slow or stalled — please retry shortly.",
                    status_code=504,
                ) from exc
            except httpx.HTTPError as exc:
                logger.error("OpenRouter HTTP error: model=%s error=%s", attempt_model, str(exc)[:500])
                if idx + 1 < len(attempt_models):
                    next_model = attempt_models[idx + 1]
                    logger.warning(
                        "Model %s failed with HTTP error %s; trying fallback %s",
                        attempt_model,
                        str(exc)[:200],
                        next_model,
                    )
                    last_error = ProviderError(f"Could not reach OpenRouter: {exc}")
                    idx += 1
                    continue
                raise ProviderError(f"Could not reach OpenRouter: {exc}") from exc

            if response.status_code >= 400:
                try:
                    body_text = response.text
                except Exception:
                    body_text = "<unreadable body>"
                logger.error(
                    "OpenRouter non-2xx: status=%s model=%s body=%s",
                    response.status_code,
                    attempt_model,
                    body_text[:2000],
                )
                logger.error(
                    "OpenRouter request diagnostic: model=%s base_url=%s payload_keys=%s tools_present=%s",
                    attempt_model,
                    str(self._client.base_url),
                    list(payload.keys()),
                    "tools" in payload,
                )

                # Account-level free quota exhaustion (HTTP 429: free-models-per-day)
                resp_headers = getattr(response, "headers", None)
                if _is_daily_free_quota_error(response.status_code, body_text, resp_headers):
                    logger.warning(
                        "OpenRouter daily free quota exhausted on model=%s (HTTP 429: free-models-per-day).",
                        attempt_model,
                    )
                    # Check if any remaining fallback models are non-free (paid) models
                    remaining_paid = [m for m in attempt_models[idx + 1 :] if not _is_free_model(m)]
                    if remaining_paid:
                        next_model = remaining_paid[0]
                        logger.info("Attempting non-free fallback model=%s after free quota exhaustion", next_model)
                        last_error = ProviderError(
                            "I'm temporarily unable to reach my AI service because the free-model limit has been reached. Please try again after the limit resets.",
                            status_code=429,
                        )
                        idx = attempt_models.index(next_model)
                        continue
                    # All remaining are free models; do not waste calls
                    raise ProviderError(
                        "I'm temporarily unable to reach my AI service because the free-model limit has been reached. Please try again after the limit resets.",
                        status_code=429,
                    )

                # Check retryable
                retryable = self._is_retryable(response.status_code, body_text)
                # Special handling for No endpoints found 404
                if response.status_code == 404 and "No endpoints found" in body_text:
                    if idx + 1 < len(attempt_models):
                        next_model = attempt_models[idx + 1]
                        logger.warning(
                            "Model %s failed with status=404 No endpoints; trying fallback %s",
                            attempt_model,
                            next_model,
                        )
                        last_error = ProviderError(
                            f"Free model '{attempt_model}' currently has no available endpoint (OpenRouter: No endpoints found for {attempt_model}). Please retry shortly or try again later.",
                            status_code=404,
                        )
                        idx += 1
                        continue
                    raise ProviderError(
                        f"Free model '{attempt_model}' currently has no available endpoint (OpenRouter: No endpoints found for {attempt_model}). Please retry shortly or try again later.",
                        status_code=404,
                    )
                if retryable and idx + 1 < len(attempt_models):
                    next_model = attempt_models[idx + 1]
                    logger.warning(
                        "Model %s failed with status=%s; trying fallback %s",
                        attempt_model,
                        response.status_code,
                        next_model,
                    )
                    last_error = ProviderError(_build_error_message(attempt_model, response), status_code=response.status_code)
                    idx += 1
                    continue
                # Not retryable or last attempt
                raise ProviderError(_build_error_message(attempt_model, response), status_code=response.status_code)

            # Success
            try:
                if not response.text or not response.text.strip():
                    raise ProviderError("OpenRouter returned an empty response", status_code=502)
                data = response.json()
                if not isinstance(data, dict):
                    raise ProviderError("OpenRouter returned an unexpected response shape", status_code=502)
                choices = data.get("choices")
                if not choices or not isinstance(choices, list) or len(choices) == 0:
                    raise ProviderError("OpenRouter response contained no choices", status_code=502)
                first_choice = choices[0]
                if not isinstance(first_choice, dict):
                    raise ProviderError("OpenRouter choice payload is malformed", status_code=502)
                choice = first_choice.get("message", {})
                if not isinstance(choice, dict):
                    raise ProviderError("OpenRouter message payload is malformed", status_code=502)
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError("OpenRouter returned an unexpected response shape", status_code=502) from exc

            content = choice.get("content") or ""
            raw_tools = choice.get("tool_calls", [])
            tool_calls: tuple = ()
            if raw_tools and isinstance(raw_tools, list):
                for tc in raw_tools:
                    if not isinstance(tc, dict):
                        continue
                    try:
                        func = tc.get("function", {})
                        if not isinstance(func, dict):
                            continue
                        fname = func.get("name", "")
                        args = func.get("arguments", "{}")
                        arg_dict: Dict[str, Any] = {}
                        if isinstance(args, dict):
                            arg_dict = args
                        elif isinstance(args, str) and args.strip():
                            try:
                                arg_dict = json.loads(args)
                            except json.JSONDecodeError:
                                try:
                                    arg_dict = eval(args, {"__builtins__": {}})  # nosec
                                    if not isinstance(arg_dict, dict):
                                        arg_dict = {}
                                except Exception:
                                    arg_dict = {}
                        if fname:
                            tool_calls = tool_calls + (ToolCall(name=fname, args=arg_dict),)
                    except Exception:
                        pass

            if idx > 0:
                logger.info("OpenRouter fallback succeeded using model=%s", attempt_model)
            else:
                logger.info("OpenRouter succeeded using model=%s", attempt_model)
            return GenerateResponse(content=content, tool_calls=tool_calls, model=attempt_model)

        # If loop exhausted without success
        if last_error is not None:
            raise last_error
        raise ProviderError(f"All {len(attempt_models)} model attempts failed for '{model}'", status_code=502)

    async def aclose(self) -> None:
        await self._client.aclose()


def _build_error_message(model: str, response: httpx.Response) -> str:
    """Build a concise, sanitized error message from an OpenRouter error response."""
    try:
        data = response.json()
        err = data.get("error", {})
        if isinstance(err, dict):
            msg = err.get("message") or err.get("msg") or str(err)
        else:
            msg = str(err)
    except Exception:
        msg = response.text or f"HTTP {response.status_code}"

    resp_headers = getattr(response, "headers", None)
    if _is_daily_free_quota_error(response.status_code, str(msg) if msg else response.text, resp_headers):
        return "I'm temporarily unable to reach my AI service because the current request limit has been reached. Please try again later."

    # Sanitize any unexpected keys or tokens from msg
    msg_clean = re.sub(r"sk-[a-zA-Z0-9_\-]+", "[REDACTED]", str(msg))
    msg_clean = re.sub(r"Bearer\s+[a-zA-Z0-9_\-]+", "Bearer [REDACTED]", msg_clean)
    return f"OpenRouter error for model '{model}': {msg_clean} (status {response.status_code})"
