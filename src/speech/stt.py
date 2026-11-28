"""Speech-to-text through the OpenAI Whisper API.

Whisper is asked for verbose output so the caller can tell a confident
transcription from a doubtful one and ask the user to repeat rather than acting
on a guess.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass

import numpy as np
from scipy.io import wavfile

from src.diagnostics import log_stage
from src.openai_errors import Failure, classify

# Nudges Whisper towards the words this assistant actually expects to hear.
VOCABULARY_HINT = (
    "Thor, ChatGPT, Gemini, Claude, Chrome, AWS Console, VS Code, Redis, "
    "open, go to, type, ask, stop listening."
)

NO_SPEECH_LIMIT = 0.6
LOGPROB_LIMIT = -0.9


class TranscriptionError(Exception):
    pass


class QuotaExhaustedError(TranscriptionError):
    """The account has no credits. Retrying cannot succeed until credits are added."""


class RateLimitedError(TranscriptionError):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class Transcript:
    text: str
    uncertain: bool = False
    reason: str = ""

    def __bool__(self) -> bool:
        return bool(self.text)


def encode_wav(audio: np.ndarray, sample_rate: int = 16_000) -> bytes:
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    buffer = io.BytesIO()
    wavfile.write(buffer, sample_rate, (clipped * 32767).astype(np.int16))
    return buffer.getvalue()


def transcribe(audio: np.ndarray, sample_rate: int = 16_000, client=None, model: str | None = None) -> Transcript:
    return transcribe_wav(encode_wav(audio, sample_rate), client=client, model=model)


def transcribe_wav(wav_bytes: bytes, client=None, model: str | None = None) -> Transcript:
    client = client or _client()
    model = model or os.getenv("STT_MODEL", "whisper-1")
    log_stage(7, f"model={model}, {len(wav_bytes)} bytes")
    try:
        result = client.audio.transcriptions.create(
            model=model,
            file=("speech.wav", io.BytesIO(wav_bytes), "audio/wav"),
            response_format="verbose_json",
            language=os.getenv("STT_LANGUAGE") or None,
            prompt=VOCABULARY_HINT,
        )
    except Exception as exc:
        log_stage(8, f"request failed: {type(exc).__name__}")
        raise _classify(exc) from exc
    transcript = _judge(result)
    log_stage(8, f"text={transcript.text!r}, uncertain={transcript.uncertain}")
    return transcript


def _judge(result) -> Transcript:
    text = (getattr(result, "text", "") or "").strip()
    segments = getattr(result, "segments", None) or []

    def mean_of(attribute: str) -> float | None:
        values = [
            getattr(s, attribute, None) if not isinstance(s, dict) else s.get(attribute)
            for s in segments
        ]
        values = [v for v in values if isinstance(v, (int, float))]
        return sum(values) / len(values) if values else None

    if not text:
        return Transcript("", uncertain=False, reason="no speech was recognised")

    no_speech = mean_of("no_speech_prob")
    logprob = mean_of("avg_logprob")
    if no_speech is not None and no_speech > NO_SPEECH_LIMIT:
        return Transcript(text, uncertain=True, reason="that sounded like background noise")
    if logprob is not None and logprob < LOGPROB_LIMIT:
        return Transcript(text, uncertain=True, reason="I am not confident I heard that correctly")
    return Transcript(text)


def _client():
    if not os.getenv("OPENAI_API_KEY"):
        raise TranscriptionError(
            "OPENAI_API_KEY is not set, so speech cannot be transcribed. "
            "Add it to .env and restart Thor."
        )
    from openai import OpenAI

    return OpenAI()


def _classify(exc: Exception) -> TranscriptionError:
    kind, retry_after = classify(exc)
    name = type(exc).__name__
    if kind is Failure.QUOTA:
        return QuotaExhaustedError(
            "The OpenAI account has no credits left, so speech cannot be transcribed. "
            "Waiting will not fix this: add credits at "
            "platform.openai.com/settings/organization/billing. Typed commands still work."
        )
    if kind is Failure.RATE_LIMIT:
        return RateLimitedError(
            f"The transcription service is rate limiting requests. ({name})", retry_after=retry_after
        )
    if kind is Failure.AUTH:
        return TranscriptionError(f"The OpenAI API key was rejected. Check OPENAI_API_KEY in .env. ({name})")
    if kind is Failure.NETWORK:
        return TranscriptionError(f"I could not reach the transcription service. Check the network. ({name})")
    return TranscriptionError(f"Transcription failed: {exc}")
