"""Application orchestrator: hotkey -> record -> transcribe -> (cleanup) -> inject.

Hotkey callbacks arrive on the pynput hook thread, which only queues them: a
slow callback there lags every keystroke on the PC. One worker starts and
stops the recorder in order; another handles finished clips, also in order. Only the
'send' target presses Enter. Any per-utterance failure is a soft cue + log
line, never a crash — the loop keeps listening.
"""

import collections
import logging
import logging.handlers
import queue
import sys
import threading
import time

from selfscribe import notices
from selfscribe.audio import Clip, Recorder
from selfscribe.config import Config, ConfigError, data_dir, load_config
from selfscribe.hotkeys import HotkeyListener
from selfscribe.inject import foreground_process_name, inject_text, is_terminal_focused
from selfscribe.stt import Transcript, TranscriptionError

log = logging.getLogger("selfscribe")


def soft_cue() -> None:
    """Non-intrusive 'that didn't count' signal."""
    try:
        if sys.platform == "darwin":
            import subprocess

            subprocess.Popen(
                ["afplay", "/System/Library/Sounds/Tink.aiff"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONASTERISK)
    except Exception:  # no audio device / unsupported platform: silent is fine
        pass


def transcribe_clip(clip: Clip, cfg: Config) -> Transcript:
    """Route to the configured STT backend."""
    from selfscribe.stt import get_transcriber

    return get_transcriber(cfg)(clip)


def sanitize_for_injection(text: str) -> str:
    """Neutralize control characters before the text is pasted and (on the
    send path) Enter is pressed.

    Injected text goes to the clipboard and is pasted into whatever app has
    focus — often a terminal. An embedded newline in a terminal paste submits
    that line, so a multi-line transcript (or a hostile/compromised STT or
    cleanup response) could run intermediate lines as shell commands. v1
    dictation is single-line, so newlines/tabs collapse to spaces and other
    C0/C1 control chars are dropped; the caller decides on Enter separately.
    """
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = "".join(ch for ch in text if ch.isprintable())
    return " ".join(cleaned.split())


def clean_text(text: str, cfg: Config, target: str) -> str:
    """Cleanup pass for targets that want it; raw text on any failure —
    pasting the uncleaned transcript beats pasting nothing."""
    from selfscribe.cleanup import CleanupKeyError, get_cleaner

    cleaner = None if cfg.cleanup_paused else get_cleaner(cfg)
    if cleaner is None:
        return text
    try:
        cleaned = cleaner(text)
    except CleanupKeyError as exc:
        cfg.cleanup_paused = True  # it can't recover: don't pay for it every time
        notices.report("cleanup", f"Cleanup is off until you restart. {exc}")
        return text
    except Exception as exc:
        log.info("[%s] cleanup failed, using the raw transcript", target)
        notices.report("cleanup", f"Cleanup failed, pasting raw text. {exc}")
        return text
    notices.clear("cleanup")
    return cleaned


def process_clip(clip: Clip, target: str, cfg: Config, inject=inject_text) -> str | None:
    """Transcribe one clip and deliver it. Returns injected text or None."""
    transcript = transcribe_clip(clip, cfg)
    text = transcript.text.strip()
    if not text:
        log.info("empty transcript (%.0fms) — nothing to inject", transcript.ms)
        soft_cue()
        return None
    cleanup_ms = None
    focused_app = foreground_process_name()
    if cfg.cleanup_enabled(target, app=focused_app):
        started = time.perf_counter()
        text = clean_text(text, cfg, target)
        cleanup_ms = (time.perf_counter() - started) * 1000
        from selfscribe.stt import apply_vocab_fixes

        # the cleanup LLM may re-case vocab terms; repair the final text too
        text = apply_vocab_fixes(
            text,
            cfg.vocab,
            fuzzy=cfg.vocab_fuzzy,
            never_fix=cfg.vocab_never_fix,
            replace=cfg.vocab_replace,
        )
    text = sanitize_for_injection(text)
    if not text:
        log.info("transcript was all control characters — nothing to inject")
        soft_cue()
        return None
    # Structural dictation commands run AFTER sanitization and only on the
    # dictate path. A newline pasted into a terminal submits that line, and
    # the command recognizer runs on untrusted STT/cleanup text — so a
    # terminal focused here would let a hostile response emit "new line" to
    # gain a line-submit primitive. The dictate path is for text fields, not
    # terminals (that's the send path's job), so we suppress command-produced
    # newlines whenever a terminal has focus: closes that vector and avoids
    # accidentally submitting a partial line into a shell.
    if target == "dictate" and cfg.commands_enabled and not is_terminal_focused():
        from selfscribe.commands import apply_commands

        text = apply_commands(text)
        if not text:
            soft_cue()
            return None
    result = inject(text, press_enter=(target == "send"))
    pasted_at = getattr(result, "pasted_at", None)
    total_ms = None
    if pasted_at is not None and clip.released_at is not None:
        total_ms = (pasted_at - clip.released_at) * 1000
    # character count only: what was said never goes to the log
    log.info("[%s] %.0fms %s: %d chars", target, transcript.ms, transcript.backend, len(text))
    from selfscribe.telemetry import record_utterance

    record_utterance(
        transcript.backend,
        transcript.ms,
        len(text),
        target,
        audio_ms=clip.duration_ms,
        cleanup_ms=cleanup_ms,
        total_ms=total_ms,
    )
    return text


RETRY_HINT = "Right-click the tray icon and pick Retry last dictation."


class App:
    def __init__(self, cfg: Config, recorder: Recorder | None = None):
        self.cfg = cfg
        self.recorder = recorder or Recorder(keep_open=cfg.keep_mic_open)
        self.on_recording_change: object = None  # Callable[[bool], None]
        # One clip at a time end-to-end: concurrent injections would race on
        # the shared clipboard inside inject_text's settle/restore sleeps.
        self._process_lock = threading.Lock()
        self._control: queue.SimpleQueue = queue.SimpleQueue()
        # Memory only, for the tray's "Copy last" and "Retry last"
        self.last_clip: tuple[Clip, str] | None = None
        self.failed: collections.deque[tuple[Clip, str]] = collections.deque(maxlen=5)
        self._clips: queue.SimpleQueue = queue.SimpleQueue()
        self.last_text: str | None = None
        self.listener = self._build_listener(cfg.hotkey_mode)

    def _build_listener(self, mode: str) -> HotkeyListener:
        return HotkeyListener(
            self.cfg.hotkey_dictate,
            self.cfg.hotkey_send,
            mode,
            on_start=lambda target: self._control.put((self._on_start, target)),
            on_stop=lambda target: self._control.put((self._on_stop, target)),
        )

    def set_hotkey_mode(self, mode: str) -> None:
        """Rebuild the listener in the new mode (tray menu switch)."""
        self.listener.stop()
        if self.recorder.recording:
            # The old tracker held the active session; without this the mic
            # stream would stay open and bleed into the next utterance.
            self.recorder.stop()
            self._notify_recording(False)
            log.info("hotkey mode switch discarded an active recording")
        self.cfg.hotkey_mode = mode
        self.listener = self._build_listener(mode)
        self.listener.start()
        log.info("hotkey mode -> %s", mode)

    def _notify_recording(self, active: bool) -> None:
        if self.on_recording_change:
            try:
                self.on_recording_change(active)
            except Exception:
                log.debug("recording indicator update failed", exc_info=True)

    def _on_start(self, target: str) -> None:
        threading.Thread(
            target=warm_connections, args=(self.cfg,), daemon=True, name="selfscribe-warm-net"
        ).start()
        try:
            self.recorder.start()
            self._notify_recording(True)
            notices.clear("mic")
            log.info("[%s] recording…", target)
        except Exception:
            log.exception("could not start recording")
            notices.report("mic", "Can't open the microphone. Check that it's plugged in.")
            soft_cue()

    def _on_stop(self, target: str) -> None:
        released_at = time.perf_counter()
        try:
            clip = self.recorder.stop()
        except Exception:
            log.exception("could not stop recording")
            notices.report("mic", "The microphone stopped working mid-recording.")
            soft_cue()
            return
        finally:
            self._notify_recording(False)
        if clip is None:
            log.info("[%s] discarded (%s)", target, self.recorder.discard_reason)
            soft_cue()
            return
        clip.released_at = released_at
        self.last_clip = (clip, target)
        self._clips.put((self._process, clip, target))

    def _process(self, clip: Clip, target: str) -> None:
        try:
            with self._process_lock:
                text = process_clip(clip, target, self.cfg)
            self.last_text = text or self.last_text
            notices.clear("dictation")
        except TranscriptionError as exc:
            log.error("[%s] %s", target, exc)
            self.failed.append((clip, target))
            notices.report("dictation", f"{exc} {RETRY_HINT}")
            soft_cue()
        except Exception:
            log.exception("[%s] unexpected failure — still listening", target)
            self.failed.append((clip, target))
            notices.report("dictation", f"That dictation failed. {RETRY_HINT}")
            soft_cue()

    def copy_last(self) -> None:
        """Tray: put the last dictation on the clipboard."""
        if self.last_text:
            _copy_for_user(self.last_text)
            notices.info("Last dictation copied.")
        else:
            notices.info("Nothing dictated yet.")

    def retry_last(self) -> None:
        """Tray: transcribe every dictation that failed, or else the last one,
        again. The result goes to the clipboard, because opening the menu moved
        focus off the text field."""
        if self.last_clip is None and not self.failed:
            notices.info("Nothing recorded yet.")
            return

        def work() -> None:
            texts, error = [], None
            with self._process_lock:
                clips = list(self.failed) or [self.last_clip]
                for item in clips:
                    try:
                        text = process_clip(*item, self.cfg, inject=lambda t, press_enter: None)
                    except Exception as exc:
                        log.warning("retry failed: %s", exc)
                        error = exc
                        break  # the rest would hit the same problem; they stay queued
                    if item in self.failed:
                        self.failed.remove(item)
                    if text:
                        texts.append(text)
            if texts:
                self.last_text = "\n".join(texts)
                _copy_for_user(self.last_text)
            if error is not None:
                got = "Copied some of it, but the rest failed." if texts else "Retry failed."
                notices.info(f"{got} {error}")
                return
            notices.clear("dictation")
            notices.info("Copied. Paste it where you want it." if texts else "No speech found.")

        threading.Thread(target=work, daemon=True, name="selfscribe-retry").start()

    def warm_local(self) -> None:
        threading.Thread(
            target=_warm_local_model, args=(self.cfg,), daemon=True, name="selfscribe-warm"
        ).start()

    @staticmethod
    def _work(jobs: queue.SimpleQueue) -> None:
        """Run (function, *args) jobs strictly in order until None arrives."""
        while (job := jobs.get()) is not None:
            action, *args = job
            try:
                action(*args)
            except Exception:
                log.exception("background job failed")

    def start(self) -> None:
        for name, jobs in (("control", self._control), ("clips", self._clips)):
            threading.Thread(
                target=self._work, args=(jobs,), daemon=True, name=f"selfscribe-{name}"
            ).start()
        self.listener.start()

    def stop(self) -> None:
        self.listener.stop()
        self._control.put(None)
        self._clips.put(None)


def _copy_for_user(text: str) -> None:
    from selfscribe.inject import _default_clipboard

    _default_clipboard().copy(text)  # stays out of Win+V history and cloud sync


class FakeRecorder(Recorder):
    """Test seam (--fake-audio): 'records' a canned WAV instead of the mic.

    The canned frames still go through Recorder._finish, so the min-length
    guard, VAD trim, and discard_reason semantics match the real pipeline.
    """

    def __init__(self, wav_path: str):
        super().__init__()
        self._wav_path = wav_path

    def start(self) -> None:
        self.discard_reason = None

    def stop(self) -> Clip | None:
        from pathlib import Path

        from selfscribe.audio import SAMPLE_RATE, clip_from_wav_bytes, resample

        clip = clip_from_wav_bytes(Path(self._wav_path).read_bytes())
        # normalize to 16 kHz like the real mic stream (webrtcvad in _finish
        # only accepts 8/16/32/48 kHz)
        pcm = resample(clip.pcm, clip.samplerate, SAMPLE_RATE)
        self.samplerate = SAMPLE_RATE
        return self._finish([pcm.reshape(-1, 1)])


def _build_tray(app: App):
    try:
        from selfscribe.tray import Tray

        tray = Tray(app.cfg, on_quit=app.stop, on_mode_change=app.set_hotkey_mode)
        tray.on_backend_change = app.warm_local
        tray.on_copy_last = app.copy_last
        tray.on_retry_last = app.retry_last
        notices.subscribe(tray.on_notice)
        app.on_recording_change = tray.set_recording
        return tray
    except Exception:
        log.exception("tray unavailable — running headless")
        return None


def warm_connections(cfg: Config) -> None:
    """Refresh the pooled HTTPS connections while the user is still talking,
    so the post-release requests skip a fresh TCP+TLS handshake after idle."""
    try:
        if cfg.stt_backend == "groq" or (cfg.stt_backend == "auto" and not _uses_gpu(cfg)):
            from selfscribe.stt import groq

            groq.warm()
        if cfg.cleanup_backend == "haiku" and not cfg.cleanup_paused:
            from selfscribe.cleanup import haiku

            haiku.warm()
    except Exception:  # best effort: the real request connects on its own
        log.debug("connection warm-up failed", exc_info=True)


def _uses_gpu(cfg: Config) -> bool:
    from selfscribe.stt import local, local_available

    return local_available() and cfg.local_device != "cpu" and local.gpu_available()


def _warm_local_model(cfg: Config) -> None:
    """Load the local model during idle listening so the first utterance
    doesn't absorb the multi-second model init. Skipped when Groq is primary."""
    if cfg.stt_backend == "groq" or (
        cfg.stt_backend == "auto" and cfg.groq_api_key and not _uses_gpu(cfg)
    ):
        return
    try:
        from selfscribe.stt import local

        log.info("speech model ready: %s", local.warm(cfg.local_model, cfg.local_device))
    except Exception as exc:
        notices.report("gpu", f"Local speech model failed to load, using the backup. {exc}")


def _setup_logging() -> None:
    """Always log to a file: the usual launches (shortcut, start at login,
    packaged app) have no console. Echo to the console when there is one."""
    path = data_dir() / "selfscribe.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.handlers.RotatingFileHandler(
            path, maxBytes=1_000_000, backupCount=2, encoding="utf-8"
        )
    ]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers
    )
    for noisy in ("httpx", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _log_to_file() -> bool:
    """Is this the packaged app (PyInstaller), with no console at all?"""
    return bool(getattr(sys, "frozen", False))


def _dialog_ui():
    """Dialog helpers when there's no console to print to: always on macOS,
    and for the packaged Windows .exe. None when running from a terminal."""
    if sys.platform == "darwin":
        from selfscribe import macos

        return macos
    if sys.platform == "win32" and _log_to_file():
        from selfscribe import winui

        return winui
    return None


def _load_config_first_run() -> Config:
    """A missing Groq key opens a setup dialog (Mac app / Windows .exe)
    instead of failing. Other config errors still raise ConfigError."""
    try:
        return load_config()
    except ConfigError as exc:
        ui = _dialog_ui()
        if ui is None or "Missing Groq API key" not in str(exc):
            raise
        from selfscribe.macos import save_groq_key

        key = ui.ask_groq_key()
        if not key:
            raise
        save_groq_key(key)
        log.info("groq key saved to config")
        return load_config()


def _check_mac_permissions() -> None:
    """Explain the macOS permissions once, and let the system prompt for
    Accessibility. Hotkeys and paste silently do nothing without it."""
    from selfscribe import macos

    if not macos.accessibility_trusted():
        macos.alert(macos.PERMISSIONS_HELP)
        macos.accessibility_trusted(prompt=True)


def run(fake_audio: str | None = None, use_tray: bool = True, single_instance: bool = True) -> int:
    _setup_logging()
    # Guard the real launcher (skip in --fake-audio dev/test runs) so
    # double-clicking the desktop icon can't stack a second hotkey listener.
    if single_instance and not fake_audio:
        from selfscribe.single_instance import acquire, notify_already_running

        if not acquire():
            print("selfscribe: already running", file=sys.stderr)
            notify_already_running()
            return 0
    try:
        cfg = _load_config_first_run()
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        log.error("%s", exc)
        ui = _dialog_ui()
        if ui is not None:
            ui.alert(f"SelfScribe can't start:\n\n{exc}")
        return 1
    if sys.platform == "darwin" and not fake_audio:
        _check_mac_permissions()

    recorder = FakeRecorder(fake_audio) if fake_audio else None
    app = App(cfg, recorder=recorder)
    if recorder is None and cfg.keep_mic_open:
        try:
            app.recorder.open()
        except Exception:  # no mic yet: the first press retries the open
            log.warning("could not open the microphone yet", exc_info=True)
    app.start()
    app.warm_local()
    print(
        f"selfscribe: listening — dictate={cfg.hotkey_dictate} "
        f"send={cfg.hotkey_send} mode={cfg.hotkey_mode} stt={cfg.stt_backend}",
        flush=True,
    )

    tray = _build_tray(app) if use_tray else None
    try:
        if tray is not None:
            try:
                tray.run()  # blocks until Quit or Ctrl+C
            except Exception:
                # pystray backend failures (no shell tray, RDP/service
                # session) degrade to headless instead of crashing
                log.exception("tray failed — continuing headless")
                tray = None
        if tray is None:
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        if tray is not None:
            tray.stop()
    finally:
        app.stop()
        app.recorder.close()
        print("selfscribe: stopped")
    return 0
