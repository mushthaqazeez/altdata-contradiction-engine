"""Resilient HTTP client for NSE/BSE public archives and corporate announcement APIs."""

from __future__ import annotations

import random
import time
from typing import Any

import httpx

DEFAULT_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
    "Connection": "keep-alive",
}

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({403, 429, 500, 502, 503, 504})


class HttpFetchError(RuntimeError):
    """Raised when an HTTP request fails after retries or returns an unexpected error status."""


class ResilientHttpClient:
    """Thin httpx wrapper with browser headers, polite pacing, and exponential backoff."""

    def __init__(
        self,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        pace_range_seconds: tuple[float, float] = (0.4, 0.8),
        client: httpx.Client | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.pace_range_seconds = pace_range_seconds
        self._owns_client = client is None
        self._client = client or httpx.Client(
            headers=DEFAULT_BROWSER_HEADERS,
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "ResilientHttpClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _pace(self) -> None:
        low, high = self.pace_range_seconds
        if high > 0:
            time.sleep(random.uniform(low, high))

    def get_bytes(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_404: bool = False,
    ) -> bytes | None:
        """Fetch raw bytes with retries & backoff. Returns None on 404 when allow_404=True."""
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            if attempt > 0:
                delay = self.backoff_base_seconds * (2 ** (attempt - 1))
                time.sleep(delay)
            self._pace()
            try:
                response = self._client.get(url, params=params, headers=headers)
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                last_exc = exc
                continue

            if response.status_code == 404 and allow_404:
                return None

            if response.status_code in RETRYABLE_STATUS_CODES:
                last_exc = HttpFetchError(
                    f"HTTP {response.status_code} from {url}"
                )
                continue

            if response.status_code >= 400:
                raise HttpFetchError(f"HTTP {response.status_code} from {url}")

            return response.content

        raise HttpFetchError(f"Failed to fetch {url} after {self.max_retries} attempts: {last_exc}") from last_exc

    def get_text(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_404: bool = False,
        encoding: str = "utf-8",
    ) -> str | None:
        content = self.get_bytes(url, params=params, headers=headers, allow_404=allow_404)
        if content is None:
            return None
        return content.decode(encoding, errors="replace")

    def get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        import json

        raw = self.get_bytes(url, params=params, headers=headers, allow_404=False)
        if raw is None:
            raise HttpFetchError(f"Empty response from {url}")
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise HttpFetchError(f"Invalid JSON from {url}: {exc}") from exc
