from __future__ import annotations

import re
import webbrowser
from typing import Any, Dict
from urllib.parse import urlparse, quote

from .interface import ToolInterface, ToolPermission, ToolResult


# Allowlisted friendly site names -> URLs
SITE_ALLOWLIST: Dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "you tube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "example": "https://example.com",
    "example.com": "https://example.com",
    "wikipedia": "https://www.wikipedia.org",
    "reddit": "https://www.reddit.com",
    "twitter": "https://twitter.com",
    "x": "https://twitter.com",
    "linkedin": "https://www.linkedin.com",
    "gmail": "https://mail.google.com",
    "facebook": "https://www.facebook.com",
    "instagram": "https://www.instagram.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.com",
}


def _normalize_url(url: str) -> str | None:
    """Validate and normalize URL to safe http/https. Returns None if invalid."""
    url = url.strip()
    if not url:
        return None
    # If no scheme, prepend https:// for bare domains like example.com
    if not re.match(r"^https?://", url, re.IGNORECASE):
        # Check if it looks like a domain
        if re.match(r"^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}(/.*)?$", url):
            url = "https://" + url
        else:
            return None
    try:
        parsed = urlparse(url)
    except Exception:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    if not parsed.netloc:
        return None
    # Block javascript:, data:, file: etc. already filtered by scheme check
    # Basic host validation
    if len(parsed.netloc) < 3 or "." not in parsed.netloc:
        return None
    return url


class OpenUrlTool(ToolInterface):
    """Safely open a website or URL in the default browser using an allowlist."""

    @property
    def name(self) -> str:
        return "open_url"

    @property
    def description(self) -> str:
        return (
            "Open a website or URL in the user's default browser. "
            "Use for requests like 'Open YouTube' or 'Open https://example.com'. "
            "Only allowlisted sites and valid http/https URLs are permitted."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "required": ["url"],
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Website name (e.g. 'YouTube') or full URL (e.g. 'https://example.com')",
                }
            },
            "additionalProperties": False,
        }

    @property
    def permission(self) -> ToolPermission:
        return ToolPermission.LOW

    def validate_args(self, args: Dict[str, Any]) -> bool:
        url = args.get("url")
        if not isinstance(url, str) or not url.strip():
            return False
        # Allow either allowlisted site name or valid http/https URL
        lower = url.strip().lower()
        if lower in SITE_ALLOWLIST:
            return True
        normalized = _normalize_url(url)
        return normalized is not None

    def execute(self, **kwargs) -> ToolResult:
        raw = kwargs.get("url", "")
        if not isinstance(raw, str):
            return ToolResult(success=False, tool=self.name, error="Invalid URL type.")
        raw_stripped = raw.strip()
        lower = raw_stripped.lower()

        # Resolve allowlisted site name first
        if lower in SITE_ALLOWLIST:
            target = SITE_ALLOWLIST[lower]
        else:
            # Try to handle site name without TLD, e.g. "youtube" already handled, but also "YouTube.com"
            # Remove scheme for lookup
            without_scheme = re.sub(r"^https?://", "", lower).strip("/").split("/")[0]
            if without_scheme in SITE_ALLOWLIST:
                target = SITE_ALLOWLIST[without_scheme]
            else:
                normalized = _normalize_url(raw_stripped)
                if not normalized:
                    return ToolResult(
                        success=False,
                        tool=self.name,
                        error=f"Invalid or unsupported URL: '{raw}'. Only http/https URLs and allowlisted sites are permitted.",
                    )
                target = normalized

        try:
            # Use webbrowser with safe URL — no shell execution
            opened = webbrowser.open(target, new=2)
            if not opened:
                # webbrowser.open returns False if no browser found, but not exception
                # Still consider it attempt; return success with warning
                return ToolResult(
                    success=True,
                    tool=self.name,
                    data={"url": target, "opened": False, "message": f"Requested to open {target}, but no browser was found."},
                )
            return ToolResult(
                success=True,
                tool=self.name,
                data={"url": target, "opened": True},
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                tool=self.name,
                error=f"Failed to open URL '{target}': {exc}",
            )
