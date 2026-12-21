"""Cleanup via Claude Haiku 5.5: fast and cheap, thinking off for latency."""

import httpx

from selfscribe.cleanup import (
    EXAMPLE_IN,
    EXAMPLE_OUT,
    SYSTEM_PROMPT,
    CleanupError,
    CleanupKeyError,
    wrap_transcript,
)

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-haiku-5-5"
MODELS_URL = "https://api.anthropic.com/v1/models"
KEEPALIVE_S = 120.0  # httpx drops idle connections after 5 s, mid-dictation
ANTHROPIC_VERSION = "2023-06-01"

_client: httpx.Client | None = None


def _get_client() -> httpx.Client:
    """Keep-alive client: skips the TCP+TLS handshake on repeat utterances."""
    global _client
    if _client is None:
        _client = httpx.Client(
            timeout=15.0, limits=httpx.Limits(keepalive_expiry=KEEPALIVE_S)
        )
    return _client


def warm() -> None:
    """Pre-open the pooled connection while the user is still talking."""
    _get_client().head(ANTHROPIC_URL, timeout=5.0)


def clean(text: str, api_key: str, timeout_s: float = 15.0) -> str:
    if not api_key:
        raise CleanupKeyError("Anthropic API key missing: set [keys].anthropic in your config.")
    response = _get_client().post(
        ANTHROPIC_URL,
        headers={
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        },
        json={
            "model": MODEL,
            "max_tokens": max(1024, len(text)),
            "thinking": {"type": "disabled"},
            "system": SYSTEM_PROMPT,
            "messages": [
                {"role": "user", "content": wrap_transcript(EXAMPLE_IN)},
                {"role": "assistant", "content": EXAMPLE_OUT},
                {"role": "user", "content": wrap_transcript(text)},
            ],
        },
        timeout=timeout_s,
    )
    if response.status_code == 401:
        raise CleanupKeyError("Anthropic rejected the API key (401): check [keys].anthropic.")
    if response.status_code >= 400:
        raise CleanupError(f"Cleanup failed ({response.status_code}): {response.text[:200]}")
    body = response.json()
    stop = body.get("stop_reason") or "end_turn"
    if stop != "end_turn":  # cut off or declined: the raw words are safer
        raise CleanupError(f"Cleanup stopped early ({stop}).")
    blocks = body.get("content", [])
    cleaned = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    if not cleaned:
        raise CleanupError("Cleanup returned empty text.")
    return cleaned
