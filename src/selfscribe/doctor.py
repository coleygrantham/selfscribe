"""First-run check: config, keys, mic, VAD, backends. `selfscribe check`."""

import sys

from selfscribe.config import Config, ConfigError, load_config

OK, FAIL, WARN = "ok  ", "FAIL", "warn"


def _line(status: str, area: str, detail: str) -> bool:
    # FAIL details go to stderr so scripts capturing diagnostics see them.
    print(f"{status} {area}: {detail}", file=sys.stderr if status == FAIL else sys.stdout)
    return status != FAIL


def check_config() -> Config | None:
    try:
        cfg = load_config()
    except ConfigError as exc:
        _line(FAIL, "config", str(exc))
        return None
    _line(OK, "config", f"loaded from {cfg.source_path or 'defaults + environment'}")
    return cfg


def check_mic() -> bool:
    try:
        import sounddevice as sd

        from selfscribe.audio import SAMPLE_RATE

        sd.check_input_settings(samplerate=SAMPLE_RATE, channels=1, dtype="int16")
        device = sd.query_devices(kind="input")
        return _line(OK, "mic", f"{device['name']} @ {SAMPLE_RATE} Hz")
    except Exception as exc:
        return _line(FAIL, "mic", f"no usable input device ({exc})")


def check_vad() -> bool:
    try:
        import numpy as np

        from selfscribe.audio import SAMPLE_RATE, trim_silence

        silence = np.zeros(SAMPLE_RATE, dtype=np.int16)
        if trim_silence(silence, SAMPLE_RATE) is not None:  # survives python -O
            raise RuntimeError("VAD flagged pure silence as speech")
        return _line(OK, "vad", "webrtcvad trims silence")
    except Exception as exc:
        return _line(FAIL, "vad", f"voice activity detection broken ({exc})")


def check_stt(cfg: Config) -> bool:
    from selfscribe.stt import local_available

    if cfg.stt_backend != "groq" and local_available():
        from selfscribe.stt import local

        name, device = local.resolve(cfg.local_model, cfg.local_device)
        if cfg.stt_backend == "local" or device == "cuda" or not cfg.groq_api_key:
            try:
                return _line(OK, "stt", f"local model ready: {local.warm(name, device)}")
            except Exception as exc:
                return _line(FAIL, "stt", f"local model failed to load ({exc})")
        _line(WARN, "stt", "auto: no usable GPU, so Groq comes first "
                           "(NVIDIA card? pip install selfscribe[gpu])")
    elif cfg.stt_backend == "local":
        return _line(FAIL, "stt", "backend=local but faster-whisper missing: "
                                  "pip install selfscribe[local]")
    if not cfg.groq_api_key:
        return _line(FAIL, "stt", "backend=groq but no key — set [keys].groq")
    try:
        import httpx

        # listing models checks the key without spending transcription quota
        response = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {cfg.groq_api_key}"},
            timeout=10,
        )
        if response.status_code == 401:
            return _line(FAIL, "stt", "groq rejected the key (401): check [keys].groq")
        response.raise_for_status()
        return _line(OK, "stt", "groq reachable, key accepted")
    except Exception as exc:
        return _line(FAIL, "stt", f"groq check failed — {exc}")


def check_cleanup(cfg: Config) -> bool:
    from selfscribe.config import cleanup_possible

    if cfg.cleanup_backend == "off":
        return _line(OK, "cleanup", "off")
    if not cleanup_possible(cfg):
        return _line(OK, "cleanup", f"{cfg.cleanup_backend} configured but off everywhere")
    if cfg.cleanup_backend == "haiku":
        if not cfg.anthropic_api_key:
            return _line(FAIL, "cleanup", "backend=haiku but no key — set [keys].anthropic")
        try:
            import httpx

            from selfscribe.cleanup.haiku import ANTHROPIC_VERSION, MODELS_URL

            response = httpx.get(
                MODELS_URL,
                headers={
                    "x-api-key": cfg.anthropic_api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                },
                timeout=10,
            )
        except Exception as exc:
            return _line(FAIL, "cleanup", f"anthropic not reachable ({type(exc).__name__})")
        if response.status_code == 401:
            return _line(
                FAIL, "cleanup", "anthropic rejected the key (401): check [keys].anthropic"
            )
        return _line(OK, "cleanup", "haiku, key accepted")
    try:
        import httpx

        response = httpx.get(f"{cfg.ollama_url.rstrip('/')}/api/tags", timeout=5)
        models = [m.get("name", "") for m in response.json().get("models", [])]
        if any(m.startswith(cfg.ollama_model.split(":")[0]) for m in models):
            return _line(OK, "cleanup", f"ollama running, {cfg.ollama_model} available")
        return _line(WARN, "cleanup", f"ollama running but {cfg.ollama_model} not pulled — "
                                      f"run: ollama pull {cfg.ollama_model}")
    except Exception:
        return _line(FAIL, "cleanup", f"ollama not reachable at {cfg.ollama_url}")


def check_permissions() -> bool:
    """macOS: Accessibility gates both the hotkey hook and the paste keystroke."""
    from selfscribe.macos import accessibility_trusted

    if accessibility_trusted():
        return _line(OK, "permissions", "Accessibility granted")
    return _line(
        FAIL,
        "permissions",
        "Accessibility not granted: System Settings > Privacy & Security > Accessibility "
        "(and Input Monitoring), turn SelfScribe on, then reopen it",
    )


def check_startup() -> bool:
    if sys.platform == "darwin":
        return _line(OK, "startup", "add SelfScribe under System Settings > General > Login Items")
    from selfscribe import startup

    state = "installed" if startup.is_installed() else (
        "not installed (optional — selfscribe startup install)"
    )
    return _line(OK, "startup", state)


def check() -> int:
    cfg = check_config()
    if cfg is None:
        return 1
    results = [
        check_mic(),
        check_vad(),
        check_stt(cfg),
        check_cleanup(cfg),
        check_startup(),
    ]
    if sys.platform == "darwin":
        results.append(check_permissions())
    if all(results):
        print("all checks passed — hold your hotkey and speak")
        return 0
    print("fix the FAIL lines above, then re-run: selfscribe check", file=sys.stderr)
    return 1
