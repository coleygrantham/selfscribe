"""Local backend selection and GPU failure handling, with a fake model."""

from types import SimpleNamespace

import numpy as np
import pytest

import selfscribe.stt as stt
from selfscribe import notices
from selfscribe.audio import SAMPLE_RATE, Clip
from selfscribe.config import Config
from selfscribe.stt import Transcript, get_transcriber, local

CLIP = Clip(pcm=np.zeros(SAMPLE_RATE, dtype=np.int16))


class FakeModel:
    def __init__(self, text="hello world", logprob=-0.2, error=None):
        self.segment = SimpleNamespace(text=text, avg_logprob=logprob)
        self.error = error

    def transcribe(self, audio, **kw):
        if self.error:
            raise self.error
        return iter([self.segment]), None


@pytest.fixture
def models(monkeypatch):
    """Fake GPU machine; models[device] picks the model."""
    table = {"cuda": FakeModel(), "cpu": FakeModel("from cpu")}
    used = []

    def get(name, device="cpu"):
        used.append((name, device))
        return table[device]

    monkeypatch.setattr(local, "_get_model", get)
    monkeypatch.setattr(local, "_gpu", True)
    monkeypatch.setattr(stt, "local_available", lambda: True)
    table["used"] = used
    return table


def groq_returns(monkeypatch, seen):
    from selfscribe.stt import groq

    monkeypatch.setattr(
        groq,
        "transcribe",
        lambda *a, **kw: seen.append(1) or Transcript("from groq", 1, "groq"),
    )


def test_model_follows_device(monkeypatch):
    monkeypatch.setattr(local, "_gpu", True)
    assert local.resolve("auto", "auto") == ("large-v3-turbo", "cuda")
    assert local.resolve("small.en", "auto") == ("small.en", "cuda")
    monkeypatch.setattr(local, "_gpu", False)
    assert local.resolve("auto", "auto") == ("base.en", "cpu")


def test_auto_prefers_gpu_and_never_calls_groq(models, monkeypatch):
    seen = []
    groq_returns(monkeypatch, seen)
    out = get_transcriber(Config(stt_backend="auto", groq_api_key="k"))(CLIP)
    assert (out.text, out.backend, seen) == ("hello world", "gpu", [])


def test_auto_moves_to_groq_when_gpu_dies(models, monkeypatch):
    seen = []
    groq_returns(monkeypatch, seen)
    models["cuda"].error = RuntimeError("CUDA out of memory")
    run = get_transcriber(Config(stt_backend="auto", groq_api_key="k"))
    assert run(CLIP).backend == "groq"
    assert "out of memory" in notices.current()
    assert run(CLIP).backend == "groq"
    assert len([u for u in models["used"] if u[1] == "cuda"]) == 1  # not tried again


def test_local_never_uploads_even_when_gpu_dies(models, monkeypatch):
    seen = []
    groq_returns(monkeypatch, seen)
    models["cuda"].error = RuntimeError("driver reset")
    out = get_transcriber(Config(stt_backend="local", groq_api_key="k"))(CLIP)
    assert (out.text, out.backend, seen) == ("from cpu", "local", [])


def test_auto_without_groq_key_uses_cpu_after_gpu_failure(models):
    models["cuda"].error = RuntimeError("driver reset")
    assert get_transcriber(Config(stt_backend="auto"))(CLIP).text == "from cpu"


def test_invented_signoff_is_dropped_but_speech_is_kept(models):
    models["cuda"] = FakeModel("Thank you.", logprob=-1.2)
    assert local.transcribe(CLIP).text == ""
    models["cuda"] = FakeModel("Thank you.", logprob=-0.3)
    assert local.transcribe(CLIP).text == "Thank you."
    models["cuda"] = FakeModel("a long mumbled sentence stays in", logprob=-1.2)
    assert local.transcribe(CLIP).text == "a long mumbled sentence stays in"


@pytest.mark.live
def test_live_gpu_is_fast_and_accurate(tts_wav):
    from selfscribe.audio import clip_from_wav_bytes

    if not local.gpu_available():
        pytest.skip("no GPU")
    local.warm()
    clip = clip_from_wav_bytes(
        tts_wav("testing one two three, the quick brown fox", "groq_live").read_bytes()
    )
    out = local.transcribe(clip)
    assert out.backend == "gpu" and "quick brown fox" in out.text.lower()
    print(f"\ngpu: {out.ms:.0f}ms")
    assert out.ms < 1500


def test_forced_gpu_is_not_retried_after_it_fails(models):
    models["cuda"].error = RuntimeError("CUDA out of memory")
    for _ in range(2):
        assert local.transcribe(CLIP, device="cuda").text == "from cpu"
    assert len([u for u in models["used"] if u[1] == "cuda"]) == 1


def test_only_a_missing_model_triggers_a_download(monkeypatch):
    faster_whisper = pytest.importorskip("faster_whisper")
    calls = []
    failure = RuntimeError("CUDA out of memory")

    def load(name, local_files_only=False, **kw):
        calls.append(local_files_only)
        if local_files_only:
            raise failure
        return "downloaded"

    monkeypatch.setattr(faster_whisper, "WhisperModel", load)
    monkeypatch.setattr(local, "_models", {})
    with pytest.raises(RuntimeError, match="out of memory"):
        local._get_model("base.en")
    assert calls == [True]
    failure = FileNotFoundError("not in the cache")
    assert local._get_model("base.en") == "downloaded"
