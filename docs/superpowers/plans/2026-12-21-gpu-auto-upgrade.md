# SelfScribe 0.3.0 Upgrade Implementation Plan

> **For agentic workers:** execute natively with superpowers:executing-plans, one commit per task.

**Goal:** Transcribe on the local GPU when there is one, never stall on a rate limit, never fail silently, and never lose a dictation.

**Architecture:** A new `auto` speech backend tries GPU, then Groq, then CPU. A small `notices` module carries problems from any pipeline stage to the tray. Recording control moves off the keyboard hook thread onto one ordered worker.

**Tech Stack:** Python 3.12, faster-whisper / ctranslate2, httpx, pynput 1.8+, pystray, ctypes for Win32.

**Spec:** the 2026-12-21 audit, summarized in the task goals below.

## Global Constraints

- `local` keeps its promise: audio never leaves the machine. Only `auto` and `groq` may upload.
- Config defaults still work for the packaged exe (Groq only, no faster-whisper).
- No dictated text in logs or telemetry, ever.
- macOS behavior is unchanged except where a fix is shared. CI must stay green on both.
- The only new dependency is `nvidia-cublas-cu12`, in an optional `gpu` extra.

## Review Focus

1. Win or Alt still held when the text is ready: paste waits for release (Task 5).
2. GPU fails mid-session (out of memory, driver reset): that dictation still completes (Task 1).
3. Prose such as "a new line of holsters" is left alone (Task 4).
4. Clipboard holds an image or copied files: still there after a paste (Task 6).
5. Every backend fails: the clip can still be retried from the tray (Task 3).

### Task 1: GPU backend and `auto`
Files: `stt/local.py`, `stt/__init__.py`, `config.py`, `app.py`, `pyproject.toml`; tests `test_stt_local.py`, `test_stt_conformance.py`
- [ ] `gpu_available() -> bool` preloads cuBLAS by full path and asks ctranslate2 for a device
- [ ] `local_model = "auto"`: `large-v3-turbo` on GPU, `base.en` on CPU. `local_device = "auto" | "cuda" | "cpu"`
- [ ] A GPU error marks the GPU bad for the session. `local` retries on CPU, `auto` moves to Groq
- [ ] Load from disk first, download only if missing. Warm with a dummy pass at startup
- [ ] Drop segments with avg_logprob < -1.0 and 4 words or fewer (noise scored -1.03 to -1.46, speech above -0.45)

### Task 2: Groq limits
Files: `stt/groq.py`, `stt/__init__.py`; test `test_stt_groq.py`
- [ ] Retry-After above 5 s raises at once and blocks that model until it expires. No request is sent while blocked
- [ ] When one Whisper model is limited, use the other (Groq counts them separately)
- [ ] `keepalive_expiry=120` on both HTTPS clients

### Task 3: Visible failures, safe logs, recovery
Files: create `notices.py`; `app.py`, `tray.py`, `telemetry.py`, `config.py`, `tests/conftest.py`
- [ ] `notices.report(key, message)`, `clear(key)`, `current()`, `subscribe(fn)`. One popup per distinct message
- [ ] Amber tray icon and tooltip while a problem is active
- [ ] Rotating log file on every launch path, 1 MB with 2 backups, character counts only
- [ ] Tray: "Copy last dictation" and "Retry last dictation". Kept in memory only
- [ ] Telemetry adds audio_ms, cleanup_ms, total_ms. `SELFSCRIBE_DATA_DIR` keeps tests out of the real file

### Task 4: Commands and names
Files: `commands.py`, `stt/__init__.py`, `config.py`, `cleanup/__init__.py`
- [ ] Match commands through punctuation. Literal after a determiner or before "of"
- [ ] Cleanup prompt keeps command phrases verbatim
- [ ] `[vocab].never_fix`, default Corey, Cory, Foley

### Task 5: Hotkeys
Files: `hotkeys.py`, `inject.py`, `app.py`
- [ ] Ignore only our own synthetic keys. Macro pads keep working
- [ ] Drop keys from the pressed set that Windows says are up
- [ ] Wait for modifiers to be released before pasting
- [ ] Recorder start and stop run on one ordered worker, not on the hook thread

### Task 6: Clipboard
Files: create `winclip.py`; `inject.py`
- [ ] Snapshot and restore every memory-backed format. Keep dictations out of Win+V history and cloud sync

### Task 7: Cleanup model
Files: `cleanup/haiku.py`, `doctor.py`
- [ ] `claude-haiku-5-5`, thinking disabled, no sampling parameters. Reject any stop_reason other than end_turn
- [ ] A 401 pauses cleanup for the session with a notice instead of failing on every dictation
- [ ] `selfscribe check` validates both keys without spending transcription quota

### Task 8: Ship
- [ ] Docs, version 0.3.0, full tests, review, PR, merge
- [ ] Reinstall and restart on this PC, verify live, remove test rows from telemetry (with a backup)
