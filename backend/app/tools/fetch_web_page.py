from __future__ import annotations

import html
import logging
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
import httpx

from .interface import ToolInterface, ToolPermission, ToolResult

logger = logging.getLogger("titan.tools.fetch_web_page")

# Security constants
MAX_PAGE_CONTENT_LENGTH = 4000
FETCH_TIMEOUT_SECONDS = 10.0
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2MB download limit

# Blocked IP patterns and schemes for safe navigation (SSRF prevention)
BLOCKED_HOST_PATTERNS = [
    re.compile(r"^(localhost|127\.\d+\.\d+\.\d+|0\.0\.0\.0|::1)$", re.IGNORECASE),
    re.compile(r"^(10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)$"),
]


def _is_safe_url(url: str) -> tuple[bool, Optional[str]]:
    """Validate that the URL is safe, HTTP/HTTPS only, and not targeting local network or files."""
    if not isinstance(url, str) or not url.strip():
        return False, "URL cannot be empty."

    raw = url.strip()
    try:
        parsed = urlparse(raw)
    except Exception:
        return False, "Malformed URL format."

    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"Unsupported URL scheme '{parsed.scheme}'. Only HTTP and HTTPS are permitted."

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return False, "URL must contain a valid domain name."

    # Check against local/private network hosts
    for pattern in BLOCKED_HOST_PATTERNS:
        if pattern.match(hostname):
            return False, "Access to local or internal network addresses is restricted."

    return True, None


def _clean_html_to_text(raw_html: str) -> str:
    """Extract clean readable text from HTML without requiring heavy external dependencies."""
    # 1. Remove script, style, head, noscript, svg, nav, footer tags
    text = re.sub(r"<(script|style|head|noscript|svg|nav|footer)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    # 2. Replace block tags and br with newlines
    text = re.sub(r"<(p|div|h[1-6]|li|br|tr)[^>]*>", "\n", text, flags=re.IGNORECASE)
    # 3. Strip all remaining tags
    text = re.sub(r"<[^>]+>", " ", text)
    # 4. Decode HTML entities
    text = html.unescape(text)
    # 5. Clean up whitespace
    lines = [line.strip() for line in text.splitlines()]
    clean_lines = [l for l in lines if l]
    cleaned = "\n".join(clean_lines)
    return cleaned[:MAX_PAGE_CONTENT_LENGTH]


class FetchWebPageTool(ToolInterface):
    """Safely fetch and extract readable text from a permitted HTTP/HTTPS web page."""

    @property
    def name(self) -> str:
        return "fetch_web_page"

    @property
    def description(self) -> str:
        return (
            "Fetch and read the text content of a permitted HTTP or HTTPS web page for research. "
            "Extracts readable article or page text."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["url"],
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full HTTP or HTTPS web page URL to inspect",
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        if not isinstance(args, dict):
            return False
        url = args.get("url")
        if not isinstance(url, str) or not url.strip():
            return False
        is_safe, _ = _is_safe_url(url)
        return is_safe

    def execute(self, **kwargs) -> ToolResult:
        raw_url = kwargs.get("url", "")
        is_safe, err = _is_safe_url(raw_url)
        if not is_safe:
            return ToolResult(
                success=False,
                tool=self.name,
                error=err or "Invalid or unsafe URL.",
            )

        url = raw_url.strip()
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 TITAN/1.0",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }

        try:
            with httpx.Client(
                timeout=FETCH_TIMEOUT_SECONDS,
                follow_redirects=True,
                headers=headers,
            ) as client:
                resp = client.get(url)
                if resp.status_code != 200:
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error=f"Web server returned HTTP {resp.status_code}.",
                    )

                content_type = resp.headers.get("content-type", "").lower()
                if "pdf" in content_type or "octet-stream" in content_type or "zip" in content_type:
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error="Binary file downloads are not permitted during web research.",
                    )

                extracted_text = _clean_html_to_text(resp.text)
                if not extracted_text.strip():
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error="No readable text content found on page.",
                    )

                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={
                        "url": str(resp.url),
                        "status_code": resp.status_code,
                        "text": extracted_text,
                    },
                )
        except httpx.TimeoutException:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Timed out fetching '{url}'.",
            )
        except Exception as exc:
            logger.warning("Failed to fetch web page '%s': %s", url, exc)
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Could not retrieve web page.",
            )
