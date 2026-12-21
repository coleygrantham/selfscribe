"""Per-utterance latency log. Local JSONL, no audio, no transcript text —
character count only, so the log can never leak what was said."""

import json
import logging
from datetime import datetime
from pathlib import Path

from selfscribe.config import data_dir

log = logging.getLogger("selfscribe")
TIMING_KEYS = {"audio_ms", "cleanup_ms", "total_ms"}
ALLOWED_KEYS = {"ts", "backend", "ms", "chars", "target"} | TIMING_KEYS


def telemetry_path() -> Path:
    return data_dir() / "telemetry.jsonl"


def record_utterance(
    backend: str,
    ms: float,
    chars: int,
    target: str,
    path: Path | None = None,
    **timings: float | None,
) -> None:
    """ms is speech-to-text alone; total_ms is key release to pasted, the wait
    the user actually feels (it includes retries and fallbacks)."""
    entry = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "backend": backend,
        "ms": round(ms, 1),
        "chars": chars,
        "target": target,
    }
    for key in TIMING_KEYS:
        if timings.get(key) is not None:
            entry[key] = round(timings[key], 1)
    try:
        path = path or telemetry_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except OSError:  # telemetry must never break dictation
        log.debug("telemetry write failed", exc_info=True)
