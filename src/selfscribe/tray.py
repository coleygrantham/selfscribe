"""Tray icon + recording indicator.

The app's mic icon (same art as the desktop/taskbar shortcut): blue tile =
listening, red = recording, amber = something needs attention (the tooltip
says what). The menu
exposes the runtime switches (cleanup override, STT backend, hotkey mode)
and Quit. Backend/cleanup changes just mutate the live Config (the pipeline
reads it per utterance); hotkey-mode changes rebuild the listener via the
callback the app provides.
"""

import sys
from collections.abc import Callable

from selfscribe import notices
from selfscribe.assets import render_icon
from selfscribe.stt import local_available

RECORDING_COLOR = (220, 50, 47, 255)
PROBLEM_COLOR = (217, 119, 6, 255)
# Win32 limits; pystray raises if a string is longer
MAX_TITLE = 127
MAX_POPUP = 255

# Precomputed: set_recording runs on the hotkey listener thread.
IDLE_IMAGE = render_icon(64)
RECORDING_IMAGE = render_icon(64, bg=RECORDING_COLOR)
PROBLEM_IMAGE = render_icon(64, bg=PROBLEM_COLOR)


class Tray:
    def __init__(
        self,
        cfg,
        on_quit: Callable[[], None],
        on_mode_change: Callable[[str], None] | None = None,
    ):
        self.cfg = cfg
        self.on_quit = on_quit
        self.on_mode_change = on_mode_change
        self.on_backend_change: Callable[[], None] | None = None
        self.on_copy_last: Callable[[], None] | None = None
        self.on_retry_last: Callable[[], None] | None = None
        self.recording = False
        self._icon = None

    # --- state -----------------------------------------------------------
    def status_text(self) -> str:
        state = "RECORDING" if self.recording else "listening"
        problem = notices.current()
        if problem and not self.recording:
            return f"SelfScribe: {problem}"
        cleanup = self.cfg.cleanup_override or "per-target"
        return (
            f"SelfScribe: {state} · {self.cfg.stt_backend} · "
            f"{self.cfg.hotkey_mode} · cleanup {cleanup}"
        )

    def _image(self):
        if self.recording:
            return RECORDING_IMAGE
        return PROBLEM_IMAGE if notices.current() else IDLE_IMAGE

    def _refresh(self, title: str | None = None) -> None:
        if self._icon is not None:
            self._icon.icon = self._image()
            self._icon.title = (title or self.status_text())[:MAX_TITLE]

    def set_recording(self, active: bool) -> None:
        self.recording = active
        self._refresh()

    def on_notice(self, message: str | None) -> None:
        """A problem appeared (popup) or cleared (None): update the icon."""
        self._refresh()
        if message and self._icon is not None:
            if sys.platform == "darwin":
                from selfscribe.macos import notify

                notify(message)
            else:
                self._icon.notify(message[:MAX_POPUP], "SelfScribe")

    # --- menu actions ----------------------------------------------------
    def _set_backend(self, backend: str) -> None:
        error = None
        has_local = local_available()
        if backend == "groq" and not self.cfg.groq_api_key:
            error = "no Groq key in config"
        elif backend == "local" and not has_local:
            error = "faster-whisper not installed"
        elif backend == "auto" and not (has_local or self.cfg.groq_api_key):
            error = "needs a Groq key or faster-whisper"
        if error:
            self._refresh(title=f"SelfScribe: can't switch to {backend} — {error}")
            return
        self.cfg.stt_backend = backend
        if self.on_backend_change:
            self.on_backend_change()
        self._refresh()

    def _set_mode(self, mode: str) -> None:
        self.cfg.hotkey_mode = mode
        if self.on_mode_change:
            self.on_mode_change(mode)
        self._refresh()

    def _cycle_cleanup(self) -> None:
        order = ["", "on", "off"]
        current = order.index(self.cfg.cleanup_override)
        self.cfg.cleanup_override = order[(current + 1) % len(order)]
        self._refresh()

    # --- pystray plumbing --------------------------------------------------
    def build_icon(self):
        import pystray

        menu = pystray.Menu(
            pystray.MenuItem(lambda item: self.status_text(), None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Copy last dictation", lambda: self.on_copy_last and self.on_copy_last()
            ),
            pystray.MenuItem(
                "Retry last dictation", lambda: self.on_retry_last and self.on_retry_last()
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "STT backend",
                pystray.Menu(
                    pystray.MenuItem(
                        "Auto (GPU, then Groq)",
                        lambda: self._set_backend("auto"),
                        checked=lambda item: self.cfg.stt_backend == "auto",
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Groq (cloud)",
                        lambda: self._set_backend("groq"),
                        checked=lambda item: self.cfg.stt_backend == "groq",
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Local (offline)",
                        lambda: self._set_backend("local"),
                        checked=lambda item: self.cfg.stt_backend == "local",
                        radio=True,
                    ),
                ),
            ),
            pystray.MenuItem(
                "Hotkey mode",
                pystray.Menu(
                    pystray.MenuItem(
                        "Hold to talk",
                        lambda: self._set_mode("hold"),
                        checked=lambda item: self.cfg.hotkey_mode == "hold",
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Press to toggle",
                        lambda: self._set_mode("toggle"),
                        checked=lambda item: self.cfg.hotkey_mode == "toggle",
                        radio=True,
                    ),
                ),
            ),
            pystray.MenuItem(
                lambda item: f"Cleanup override: {self.cfg.cleanup_override or 'per-target'}",
                lambda: self._cycle_cleanup(),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda: self._quit()),
        )
        self._icon = pystray.Icon(
            "selfscribe", self._image(), self.status_text()[:MAX_TITLE], menu
        )
        return self._icon

    def _quit(self) -> None:
        if self._icon is not None:
            self._icon.stop()
        self.on_quit()

    def run(self) -> None:
        """Blocks until Quit; call from the main thread."""
        self.build_icon().run()

    def stop(self) -> None:
        if self._icon is not None:
            self._icon.stop()
