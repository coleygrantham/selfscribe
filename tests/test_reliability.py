"""Failures are visible, recoverable, and never leak what was said."""

import json
import logging
import sys

import numpy as np
import pytest

import selfscribe.app as app_module
from selfscribe import inject as inject_module
from selfscribe import keystate, notices, telemetry
from selfscribe.app import App
from selfscribe.audio import SAMPLE_RATE, Clip
from selfscribe.config import Config
from selfscribe.hotkeys import ComboTracker, HotkeyListener
from selfscribe.inject import InjectionResult, inject_text
from selfscribe.stt import Transcript, TranscriptionError
from selfscribe.tray import IDLE_IMAGE, MAX_TITLE, PROBLEM_IMAGE, Tray


def clip():
    return Clip(pcm=np.ones(SAMPLE_RATE, dtype=np.int16))


# --- notices + tray -----------------------------------------------------------
def test_notice_pops_up_once_and_clears():
    seen = []
    notices.subscribe(seen.append)
    notices.report("stt", "limit")
    notices.report("stt", "limit")
    notices.clear("stt")
    notices.clear("stt")
    assert seen == ["limit", None]
    assert notices.current() is None


def test_tray_shows_problems_within_windows_limits():
    tray = Tray(Config(groq_api_key="k"), on_quit=lambda: None)
    icon = tray.build_icon()
    popups = []
    icon.notify = lambda message, title: popups.append(message)
    notices.subscribe(tray.on_notice)
    notices.report("x", "p" * 400)
    assert icon.icon is PROBLEM_IMAGE and len(icon.title) <= MAX_TITLE
    if sys.platform != "darwin":
        assert len(popups) == 1 and len(popups[0]) <= 255
    notices.clear("x")
    assert icon.icon is IDLE_IMAGE


def test_auto_backend_can_be_picked_without_a_groq_key(monkeypatch):
    import selfscribe.tray as tray_module

    cfg = Config(stt_backend="local")
    tray = Tray(cfg, on_quit=lambda: None)
    monkeypatch.setattr(tray_module, "local_available", lambda: False)
    tray._set_backend("auto")
    assert cfg.stt_backend == "local"
    monkeypatch.setattr(tray_module, "local_available", lambda: True)
    tray._set_backend("auto")
    assert cfg.stt_backend == "auto"


# --- recovery -----------------------------------------------------------------
def test_failed_dictation_can_be_retried_to_clipboard(monkeypatch):
    copied, infos = [], []
    monkeypatch.setattr(app_module, "soft_cue", lambda: None)
    monkeypatch.setattr(app_module, "_copy_for_user", copied.append)

    def down(c, cfg):
        raise TranscriptionError("Groq unreachable.")

    monkeypatch.setattr(app_module, "transcribe_clip", down)
    app = App(Config(groq_api_key="k"))
    app.last_clip = (clip(), "send")
    app._process(*app.last_clip)
    assert "Retry last dictation" in notices.current()

    monkeypatch.setattr(
        app_module, "transcribe_clip", lambda c, cfg: Transcript("saved it", 1.0, "gpu")
    )
    import threading

    done = threading.Event()
    notices.subscribe(lambda m: (infos.append(m), m and done.set()))
    app.retry_last()
    assert done.wait(5)
    assert copied == ["saved it"] and notices.current() is None
    app.copy_last()
    assert copied == ["saved it", "saved it"]


def test_retry_recovers_every_failed_clip_not_the_newest_recording(monkeypatch):
    import threading

    copied, done, down = [], threading.Event(), [True]
    monkeypatch.setattr(app_module, "soft_cue", lambda: None)
    monkeypatch.setattr(app_module, "_copy_for_user", copied.append)

    def transcribe(c, cfg):
        if down[0]:
            raise TranscriptionError("Groq unreachable.")
        return Transcript(f"clip {c.released_at:.0f}", 1.0, "gpu")

    monkeypatch.setattr(app_module, "transcribe_clip", transcribe)
    app = App(Config(groq_api_key="k"))
    clips = [clip() for _ in range(3)]
    for n, c in enumerate(clips):
        c.released_at = float(n)
    app._process(clips[0], "send")
    app._process(clips[1], "send")
    app.last_clip = (clips[2], "send")  # recorded meanwhile
    down[0] = False
    notices.subscribe(lambda m: m and done.set())
    app.retry_last()
    assert done.wait(5)
    assert copied == ["clip 0\nclip 1"] and not app.failed


def test_clips_are_processed_in_the_order_they_were_spoken():
    import queue
    import time

    jobs, order = queue.SimpleQueue(), []
    jobs.put((lambda n: (time.sleep(0.05), order.append(n)), 1))
    jobs.put((lambda n: 1 / 0, 2))  # a crash must not stop the worker
    jobs.put((order.append, 3))
    jobs.put(None)
    App._work(jobs)
    assert order == [1, 3]


# --- privacy ------------------------------------------------------------------
def test_dictated_text_never_reaches_the_log(monkeypatch, caplog):
    monkeypatch.setattr(
        app_module, "transcribe_clip", lambda c, cfg: Transcript("my secret plan", 5.0, "gpu")
    )
    with caplog.at_level(logging.DEBUG):
        app_module.process_clip(
            clip(), "send", Config(groq_api_key="k"), inject=lambda t, press_enter: None
        )
    assert "14 chars" in caplog.text and "secret" not in caplog.text


def test_logging_works_without_a_console(monkeypatch, tmp_path):
    """Shortcut launches run pythonw, where sys.stderr is None."""
    monkeypatch.setenv("SELFSCRIBE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "stderr", None)
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    level = root.level
    try:
        app_module._setup_logging()
        logging.getLogger("selfscribe").warning("visible")
        for handler in root.handlers:
            handler.close()
    finally:
        root.setLevel(level)
    assert "visible" in (tmp_path / "selfscribe.log").read_text(encoding="utf-8")


def test_telemetry_records_the_wait_the_user_feels(monkeypatch, tmp_path):
    monkeypatch.setenv("SELFSCRIBE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        app_module, "transcribe_clip", lambda c, cfg: Transcript("hi", 5.0, "gpu")
    )
    c = clip()
    c.released_at = 10.0
    app_module.process_clip(
        c, "send", Config(groq_api_key="k"),
        inject=lambda t, press_enter: InjectionResult("paste", pasted_at=10.25),
    )
    row = json.loads((tmp_path / "telemetry.jsonl").read_text())
    assert row["total_ms"] == 250.0 and row["audio_ms"] == 1000.0
    assert set(row) <= telemetry.ALLOWED_KEYS


# --- hotkeys ------------------------------------------------------------------
def make_tracker(is_down):
    events = []
    tracker = ComboTracker(
        {"dictate": frozenset({"ctrl", "windows"})}, "hold",
        lambda t: events.append("start"), lambda t: events.append("stop"), is_down=is_down,
    )
    return tracker, events


def test_missed_key_release_does_not_arm_the_hotkey():
    tracker, events = make_tracker(lambda key: key == "ctrl")
    tracker.handle("windows", True)  # Win+L: the release never arrives
    tracker.handle("ctrl", True)
    assert events == []


def test_unknown_key_state_changes_nothing():
    tracker, events = make_tracker(lambda key: None)
    tracker.handle("ctrl", True)
    tracker.handle("windows", True)
    assert events == ["start"]


def test_only_our_own_synthetic_keys_are_ignored(monkeypatch):
    from pynput import keyboard as pk

    events = []
    listener = HotkeyListener("f13", "f14", "hold", events.append, lambda t: None)
    listener.tracker.is_down = None
    monkeypatch.setattr(inject_module, "_sending_until", float("inf"))
    listener._on_event(pk.Key.f13, True, pk.KeyCode, injected=True)
    assert events == []
    monkeypatch.setattr(inject_module, "_sending_until", 0.0)
    listener._on_event(pk.Key.f13, True, pk.KeyCode, injected=True)  # macro pad
    assert events == ["dictate"]


def test_wait_for_modifiers():
    held = iter([True, True])
    slept = []
    assert keystate.wait_modifiers_released(
        down=lambda k: k == "windows" and next(held, False), sleep=slept.append
    )
    assert len(slept) == 2
    now = iter(range(100))
    assert not keystate.wait_modifiers_released(
        timeout_s=5, down=lambda k: True, sleep=lambda s: None, clock=lambda: next(now)
    )


def test_paste_and_enter_both_wait_for_released_keys():
    order = []

    class Keys:
        def paste(self, use_shift):
            order.append("paste")

        def enter(self):
            order.append("enter")

    class Board:
        def paste(self):
            return "old"

        def copy(self, value):
            order.append(value)

    inject_text(
        "new", press_enter=True, keys=Keys(), clipboard=Board(), sleep=lambda s: None,
        terminal_focused=False, wait_released=lambda: order.append("wait"),
    )
    assert order == ["wait", "new", "wait", "paste", "wait", "enter", "old"]


# --- clipboard ----------------------------------------------------------------
@pytest.mark.live
@pytest.mark.skipif(sys.platform != "win32", reason="Win32 clipboard")
def test_live_clipboard_image_survives():
    """Touches the real clipboard, then puts back what was there."""
    import io
    import struct

    from PIL import Image, ImageGrab

    from selfscribe import winclip

    before = winclip.paste()
    try:
        buf = io.BytesIO()
        Image.new("RGB", (40, 30), (12, 200, 99)).save(buf, "BMP")
        dib = buf.getvalue()[14:]
        assert struct.unpack("<I", dib[:4])[0] == 40
        winclip.copy({8: dib})
        saved = winclip.paste()
        winclip.copy("dictated text")
        assert winclip.paste()[13].decode("utf-16-le").rstrip("\0") == "dictated text"
        winclip.copy(saved)
        image = ImageGrab.grabclipboard()
        assert image.size == (40, 30) and image.convert("RGB").getpixel((5, 5)) == (12, 200, 99)
    finally:
        winclip.copy(before)
