"""Is a key physically down right now? Windows only; None = can't tell."""

import sys
import time

_VK = {"ctrl": (0x11,), "alt": (0x12,), "shift": (0x10,), "windows": (0x5B, 0x5C)}
MODIFIERS = tuple(_VK)


def _codes(name: str) -> tuple[int, ...]:
    if name in _VK:
        return _VK[name]
    if len(name) == 1 and name.isascii() and name.isalnum():
        return (ord(name.upper()),)
    if name[:1] == "f" and name[1:].isdigit() and 1 <= int(name[1:]) <= 24:
        return (0x6F + int(name[1:]),)
    return ()


def is_down(name: str) -> bool | None:
    codes = _codes(name)
    if sys.platform != "win32" or not codes:
        return None
    import ctypes

    state = ctypes.windll.user32.GetAsyncKeyState
    return any(state(vk) & 0x8000 for vk in codes)


def wait_modifiers_released(
    timeout_s: float = 120.0, down=is_down, sleep=time.sleep, clock=time.monotonic
) -> bool:
    """Block until Ctrl/Alt/Shift/Win are all up. Pasting while the user holds
    the hotkey (still letting go, or already on the next dictation) would turn
    Ctrl+V into Ctrl+Win+V, and Enter into Ctrl+Win+Enter (Narrator)."""
    deadline = clock() + timeout_s
    while any(down(m) for m in MODIFIERS):
        if clock() >= deadline:
            return False
        sleep(0.01)
    return True
