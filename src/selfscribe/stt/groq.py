"""Groq Whisper transcription — the primary, fast STT backend.

Request shape proven in the HitList voice spike (whisper-large-v3 there,
-turbo here for speed). A 429 with a short Retry-After (per-minute limit)
waits it out; a long one (daily limit) fails at once and that model is
skipped until the limit resets, so dictation never stalls on it.
A dropped keep-alive connection or a 5xx retries; a timeout does not (the
caller falls back to the local backend instead of waiting again).
"""

import time

import httpx

from selfscribe.audio import Clip
from selfscribe.stt import BackendUnavailable, RateLimited, Transcript, TranscriptionError

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_MODEL = "whisper-large-v3-turbo"
MODELS = (DEFAULT_MODEL, "whisper-large-v3")  # separate quotas
MAX_TRIES = 3
BACKOFF_S = 2.0
MAX_RETRY_AFTER_S = 5.0  # longer than this is a quota, not a burst: don't wait
KEEPALIVE_S = 120.0  # httpx drops idle connections after 5 s, mid-dictation

_blocked_until: dict[str, float] = {}  # model -> time.monotonic() when usable again

_client: httpx.Client | None = None


def _get_client() -> httpx.Client:
    """Keep-alive client: skips the TCP+TLS handshake on repeat utterances."""
    global _client
    if _client is None:
        _client = httpx.Client(
            timeout=30.0, limits=httpx.Limits(keepalive_expiry=KEEPALIVE_S)
        )
    return _client


def warm() -> None:
    """Open (or refresh) the pooled connection while the user is still
    talking, so the real upload skips the TCP+TLS handshake after idle."""
    _get_client().head(GROQ_TRANSCRIPTION_URL, timeout=5.0)


def transcribe(
    clip: Clip,
    api_key: str,
    initial_prompt: str = "",
    model: str = DEFAULT_MODEL,
    language: str = "en",
    timeout_s: float = 15.0,
    _sleep=time.sleep,
) -> Transcript:
    """Send a trimmed clip to Groq; return text + latency."""
    if not api_key:
        raise TranscriptionError("Groq API key missing — set [keys].groq in your config.")
    if _blocked_until.get(model, 0.0) > time.monotonic():
        raise _limit_error(model)
    data = {"model": model, "response_format": "json", "language": language}
    if initial_prompt:
        data["prompt"] = initial_prompt

    wav = clip.wav_bytes()
    started = time.perf_counter()
    for attempt in range(1, MAX_TRIES + 1):
        try:
            response = _get_client().post(
                GROQ_TRANSCRIPTION_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": ("clip.wav", wav, "audio/wav")},
                data=data,
                timeout=timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise BackendUnavailable(f"Groq timed out after {timeout_s:.0f}s.") from exc
        except httpx.TransportError as exc:
            # usually a keep-alive connection the server already closed
            if attempt == MAX_TRIES:
                raise BackendUnavailable(
                    f"Groq unreachable ({type(exc).__name__}): check your connection."
                ) from exc
            continue
        if response.status_code == 429:
            delay = _retry_delay(response.headers.get("retry-after"), attempt)
            if delay > MAX_RETRY_AFTER_S:
                _blocked_until[model] = time.monotonic() + delay
                raise _limit_error(model)
            if attempt == MAX_TRIES:
                raise _limit_error(model)
            _sleep(delay)
            continue
        if response.status_code >= 500 and attempt < MAX_TRIES:
            _sleep(0.5 * attempt)
            continue
        if response.status_code == 401:
            raise TranscriptionError("Groq rejected the API key (401) — check [keys].groq.")
        if response.status_code >= 500:
            raise BackendUnavailable(f"Groq server error ({response.status_code}).")
        if response.status_code >= 400:
            raise TranscriptionError(
                f"Groq transcription failed ({response.status_code}): {response.text[:200]}"
            )
        elapsed_ms = (time.perf_counter() - started) * 1000
        return Transcript(
            text=response.json().get("text", "").strip(),
            ms=elapsed_ms,
            backend="groq",
        )
    raise TranscriptionError("Groq transcription failed after retries.")


def _limit_error(model: str) -> RateLimited:
    left = _blocked_until.get(model, 0.0) - time.monotonic()
    when = f"for about {max(1, round(left / 60))} min" if left > 0 else "for a few seconds"
    return RateLimited(f"Groq rate limit reached (429) on {model} {when}.")


def _retry_delay(retry_after: str | None, attempt: int) -> float:
    try:
        return float(retry_after) if retry_after else BACKOFF_S * attempt
    except ValueError:  # HTTP-date form: not worth parsing for a dictation retry
        return BACKOFF_S * attempt
