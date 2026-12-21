"""Local faster-whisper backend: free, offline, private.

Uses the NVIDIA GPU when there is one (Whisper turbo in ~0.15 s for a short
clip), otherwise a small CPU model. Models load once per process; inference
makes no network calls once the model is on disk.
"""

import importlib.util
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

from selfscribe.audio import Clip, resample
from selfscribe.stt import Transcript, TranscriptionError

log = logging.getLogger("selfscribe")

GPU_MODEL = "large-v3-turbo"
CPU_MODEL = "base.en"
WHISPER_RATE = 16000
# Whisper invents a short sign-off ("Thank you.") for noise. Measured on turbo:
# noise scores -1.03 to -1.46, speech stays above -0.45. Length-limited so a
# long mumbled sentence is never dropped.
NOISE_LOGPROB = -1.0
NOISE_MAX_WORDS = 4

_models: dict[tuple[str, str], object] = {}
_models_lock = threading.Lock()  # warm-preload thread races the first utterance
_gpu: bool | None = None  # None = not probed yet


class GpuError(TranscriptionError):
    """The GPU could not run the model; another device or backend might."""


def _preload_cublas() -> None:
    """ctranslate2 finds cuBLAS by name; loading the pip copy by full path
    first means nothing has to be added to PATH."""
    if sys.platform != "win32":
        return
    import ctypes

    spec = importlib.util.find_spec("nvidia")
    for root in (spec.submodule_search_locations or []) if spec else []:
        for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
            dll = Path(root) / "cublas" / "bin" / name
            if dll.exists():
                ctypes.CDLL(str(dll))
    ctypes.CDLL("cublas64_12.dll")  # raises if neither pip nor the system has it


def gpu_available() -> bool:
    global _gpu
    if _gpu is None:
        try:
            import ctranslate2

            _gpu = ctranslate2.get_cuda_device_count() > 0
            if _gpu:
                _preload_cublas()
        except Exception as exc:
            log.info("no usable GPU for speech to text (%s)", exc)
            _gpu = False
    return _gpu


def _disable_gpu(exc: Exception) -> None:
    """Out of memory, driver reset...: stop using the GPU until restart."""
    global _gpu
    _gpu = False
    with _models_lock:
        for key in [k for k in _models if k[1] == "cuda"]:
            del _models[key]
    log.warning("GPU transcription failed (%s), GPU off until restart", exc)


def resolve(model: str, device: str) -> tuple[str, str]:
    """(model name, 'cuda' | 'cpu') for the configured values."""
    if device == "auto":
        device = "cuda" if gpu_available() else "cpu"
    elif _gpu is False:  # it already failed once: don't pay for that every time
        device = "cpu"
    if model == "auto":
        model = GPU_MODEL if device == "cuda" else CPU_MODEL
    return model, device


def _get_model(name: str, device: str = "cpu"):
    with _models_lock:
        key = (name, device)
        if key not in _models:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise TranscriptionError(
                    "Local backend needs faster-whisper. Run: pip install selfscribe[local]"
                ) from exc
            if device == "cuda":
                _preload_cublas()
            kwargs = {
                "device": device,
                "compute_type": "int8_float16" if device == "cuda" else "int8",
            }
            try:  # from disk first: no Hugging Face round trip, works offline
                _models[key] = WhisperModel(name, local_files_only=True, **kwargs)
            except Exception as exc:
                # only a missing model is worth a download, not a broken GPU
                missing = isinstance(exc, FileNotFoundError) or "unable to open" in str(exc).lower()
                if not missing:
                    raise
                log.info("downloading speech model %s", name)
                _models[key] = WhisperModel(name, **kwargs)
        return _models[key]


def _run(audio: np.ndarray, name: str, device: str, initial_prompt: str) -> str:
    segments, _info = _get_model(name, device).transcribe(
        audio,
        language="en",
        initial_prompt=initial_prompt or None,
        # each 30 s window decodes independently: stops the repetition loops
        # Whisper can fall into on long toggle-mode clips
        condition_on_previous_text=False,
    )
    return " ".join(s.text.strip() for s in segments if not _is_noise(s)).strip()


def _is_noise(segment) -> bool:
    return (
        segment.avg_logprob < NOISE_LOGPROB and len(segment.text.split()) <= NOISE_MAX_WORDS
    )


def warm(model: str = "auto", device: str = "auto") -> str:
    """Load the model and run it once, so the first dictation is full speed."""
    name, dev = resolve(model, device)
    try:
        _run(np.zeros(WHISPER_RATE, dtype=np.float32), name, dev, "")
    except Exception as exc:
        if dev != "cuda":
            raise
        _disable_gpu(exc)
        raise GpuError(f"GPU speech model failed to load ({exc})") from exc
    return f"{name} on {dev}"


def transcribe(
    clip: Clip,
    model_name: str = "auto",
    initial_prompt: str = "",
    device: str = "auto",
    cpu_retry: bool = True,
) -> Transcript:
    """cpu_retry=False lets the caller try a better backend than the CPU
    after a GPU failure (GpuError)."""
    started = time.perf_counter()
    # faster-whisper assumes 16 kHz for raw ndarray input; resample anything
    # else so it isn't interpreted at the wrong speed.
    pcm = resample(clip.pcm, clip.samplerate, WHISPER_RATE)
    audio = pcm.astype(np.float32) / 32768.0
    name, dev = resolve(model_name, device)
    try:
        text = _run(audio, name, dev, initial_prompt)
    except TranscriptionError:
        raise
    except Exception as exc:
        if dev != "cuda":
            raise TranscriptionError(f"Local transcription failed: {exc}") from exc
        _disable_gpu(exc)
        if not cpu_retry:
            raise GpuError(f"GPU transcription failed ({exc})") from exc
        dev = "cpu"
        text = _run(audio, CPU_MODEL, dev, initial_prompt)
    return Transcript(
        text=text,
        ms=(time.perf_counter() - started) * 1000,
        backend="gpu" if dev == "cuda" else "local",
    )
