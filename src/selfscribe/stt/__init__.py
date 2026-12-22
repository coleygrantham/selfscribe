"""Speech-to-text backends. All expose transcribe(clip, ...) -> Transcript."""

import importlib.util
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from selfscribe import notices

log = logging.getLogger("selfscribe")


def local_available() -> bool:
    """Is the optional faster-whisper backend installed?"""
    return importlib.util.find_spec("faster_whisper") is not None


@dataclass
class Transcript:
    text: str
    ms: float  # end-to-end transcription latency
    backend: str


class TranscriptionError(Exception):
    """Transcription failed; message is one printable line for the user."""


class BackendUnavailable(TranscriptionError):
    """Outage-type failure (timeout, unreachable, 5xx, rate limit) where
    another backend could still succeed. Not raised for a bad key or request."""


class RateLimited(BackendUnavailable):
    """This model's quota is used up; another model may still have some."""


def vocab_prompt(vocab: list[str]) -> str:
    """Whisper initial_prompt biasing proper nouns upstream (SS-11).

    Whisper treats initial_prompt as preceding transcript context, so a
    natural sentence naming the terms biases better than a bare list.
    """
    if not vocab:
        return ""
    return f"This dictation may mention: {', '.join(vocab)}."


def _edit_distance(a: str, b: str) -> int:
    if abs(len(a) - len(b)) > 1:
        return 2  # capped: we only care about distance <= 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _term_pattern(term: str) -> str | None:
    """Case/spacing-tolerant regex for a vocab term (HitList ~ hitlist ~ hit list).

    None for terms with non-alphanumeric characters ('.NET', 'C++'): dropping
    the symbols would make the pattern match ordinary words ('net', 'c') and
    rewrite them — safer to leave such terms to the prompt bias alone.
    """
    if not re.fullmatch(r"[A-Za-z0-9 ]+", term):
        return None
    parts = re.findall(r"[A-Z]+[a-z0-9]*|[a-z0-9]+", term)
    if not parts:
        return None
    return r"\b" + r"\s?".join(re.escape(p) for p in parts) + r"\b"


def apply_replacements(text: str, replace: dict[str, str]) -> str:
    """Swap known mishearings ("pain 2" -> "pane 2"): whole words, any case,
    longest phrase first. One pass, so a result is never replaced again."""
    if not replace:
        return text
    by_lower = {" ".join(k.lower().split()): v for k, v in replace.items()}
    phrases = sorted(by_lower, key=len, reverse=True)
    body = "|".join(r"\s+".join(map(re.escape, p.split())) for p in phrases)
    return re.sub(
        rf"(?<!\w)(?:{body})(?!\w)",
        lambda m: by_lower[" ".join(m.group(0).lower().split())],
        text,
        flags=re.IGNORECASE,
    )


def apply_vocab_fixes(
    text: str,
    vocab: list[str],
    fuzzy: bool = True,
    never_fix: Iterable[str] = (),
    replace: dict[str, str] | None = None,
) -> str:
    """Deterministic post-STT repair toward the exact configured term forms.

    The initial_prompt bias gets the sound right but models still pick their
    own spelling/casing (Groq turbo renders a clearly-biased 'Coley' as
    'Cooley'). Two passes: (1) case/spacing repair of direct matches;
    (2) optional edit-distance-1 repair, capitalized tokens only, so common
    lowercase words are never touched. The fuzzy pass trades a rare false
    positive for reliable proper-noun repair: list real names it should leave
    alone in [vocab].never_fix, or turn it off with [vocab].fuzzy = false.
    Zero latency, any backend. [vocab.replace] mishearings are swapped first.
    """
    text = apply_replacements(text, replace or {})
    for term in vocab:
        pattern = _term_pattern(term)
        if pattern:
            text = re.sub(pattern, lambda m, t=term: t, text, flags=re.IGNORECASE)
    if not fuzzy:
        return text
    terms_by_lower = {t.lower(): t for t in vocab if " " not in t and t.isalnum()}
    protected = {name.lower() for name in never_fix}

    def fix_token(match: re.Match) -> str:
        token = match.group(0)
        low = token.lower()
        if low in terms_by_lower:  # already a vocab term — immune to fuzzy rewrite
            return terms_by_lower[low]
        if low in protected:
            return token
        for term_low, term in terms_by_lower.items():
            if len(term_low) >= 4 and _edit_distance(low, term_low) == 1:
                return term
        return token

    return re.sub(r"\b[A-Z][A-Za-z]+\b", fix_token, text)


def _groq(clip, cfg, prompt: str) -> Transcript:
    """Groq, moving to its other Whisper model when the first is rate limited
    (each model has its own daily quota)."""
    from selfscribe.stt import groq

    models = [cfg.groq_model, *(m for m in groq.MODELS if m != cfg.groq_model)]
    for i, model in enumerate(models):
        try:
            return groq.transcribe(clip, cfg.groq_api_key, initial_prompt=prompt, model=model)
        except RateLimited as exc:
            if i == len(models) - 1:
                raise
            log.info("%s Trying %s.", exc, models[i + 1])
    raise AssertionError("unreachable")


def _local(clip, cfg, prompt: str, **kw) -> Transcript:
    from selfscribe.stt import local

    return local.transcribe(
        clip, cfg.local_model, initial_prompt=prompt, device=cfg.local_device, **kw
    )


def _groq_then_local(clip, cfg, prompt: str) -> Transcript:
    try:
        transcript = _groq(clip, cfg, prompt)
    except BackendUnavailable as exc:
        if not local_available():
            raise
        # a network blip or limit shouldn't lose the utterance
        notices.report("stt", f"{exc} Using the local model for now.")
        return _local(clip, cfg, prompt)
    notices.clear("stt")
    return transcript


def _auto(clip, cfg, prompt: str) -> Transcript:
    """Best available: GPU, then Groq, then CPU."""
    if local_available():
        from selfscribe.stt import local

        if not cfg.groq_api_key:
            return _local(clip, cfg, prompt)
        if cfg.local_device != "cpu" and local.gpu_available():
            try:
                transcript = _local(clip, cfg, prompt, cpu_retry=False)
                notices.clear("stt")
                return transcript
            except local.GpuError as exc:
                notices.report("gpu", f"{exc}. Using Groq until you restart SelfScribe.")
    return _groq_then_local(clip, cfg, prompt)


def get_transcriber(cfg) -> Callable[..., Transcript]:
    """transcribe(clip) for the configured backend. 'local' never uploads."""
    run = {"local": _local, "auto": _auto}.get(cfg.stt_backend, _groq_then_local)
    prompt = vocab_prompt(cfg.vocab)

    def transcribe_with_vocab(clip) -> Transcript:
        transcript = run(clip, cfg, prompt)
        transcript.text = apply_vocab_fixes(
            transcript.text,
            cfg.vocab,
            fuzzy=cfg.vocab_fuzzy,
            never_fix=cfg.vocab_never_fix,
            replace=cfg.vocab_replace,
        )
        return transcript

    return transcribe_with_vocab
