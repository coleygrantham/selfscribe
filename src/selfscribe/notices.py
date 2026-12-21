"""Current problems the user should know about, from any pipeline stage.

The app has no window, so a failure that only reaches a log file is invisible.
Stages call report()/clear(); the tray subscribes and shows them.
"""

import logging
import threading
from collections.abc import Callable

log = logging.getLogger("selfscribe")

_lock = threading.Lock()
_active: dict[str, str] = {}
_listener: Callable[[str | None], None] | None = None


def subscribe(listener: Callable[[str | None], None] | None) -> None:
    """listener(message) on a new problem, listener(None) when one clears."""
    global _listener
    _listener = listener


def _notify(message: str | None) -> None:
    if _listener is not None:
        try:
            _listener(message)
        except Exception:  # an indicator must never break dictation
            log.debug("notice listener failed", exc_info=True)


def report(key: str, message: str) -> None:
    """Raise a problem. Repeats of the same message stay quiet."""
    with _lock:
        if _active.get(key) == message:
            return
        _active[key] = message
    log.warning("%s", message)
    _notify(message)


def info(message: str) -> None:
    """One-off confirmation, not a lasting problem."""
    _notify(message)


def clear(key: str) -> None:
    with _lock:
        if _active.pop(key, None) is None:
            return
    _notify(None)


def current() -> str | None:
    with _lock:
        return next(reversed(_active.values()), None)


def reset() -> None:
    with _lock:
        _active.clear()
