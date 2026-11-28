"""Choose the speech-to-text provider from .env.

STT_PROVIDER   openai (default) or local
STT_FALLBACK   none (default) or openai, used only when the local provider fails

With STT_PROVIDER=local, OpenAI is never called unless STT_FALLBACK=openai.
"""

from __future__ import annotations

import os
import threading

import numpy as np

from src.speech import local_stt, stt
from src.speech.stt import Transcript, TranscriptionError


def provider_name() -> str:
    return os.getenv("STT_PROVIDER", "").strip().lower() or "openai"


def fallback_enabled() -> bool:
    return os.getenv("STT_FALLBACK", "").strip().lower() == "openai"


def transcribe(audio: np.ndarray) -> Transcript:
    name = provider_name()
    if name == "openai":
        return stt.transcribe(audio)
    if name != "local":
        # A typo must not quietly send audio to a paid service.
        raise TranscriptionError(f"STT_PROVIDER='{name}' is not recognised. Use 'local' or 'openai'.")
    try:
        return local_stt.engine.transcribe(audio)
    except TranscriptionError as exc:
        if not fallback_enabled():
            raise
        print(f"! {exc}\n> STT_FALLBACK=openai: sending this utterance to OpenAI (paid).")
        return stt.transcribe(audio)


def describe() -> str:
    name = provider_name()
    if name == "openai":
        return "OpenAI Whisper (cloud, paid)"
    if name != "local":
        return f"unrecognised STT_PROVIDER '{name}', so speech will not be transcribed"
    fallback = "OpenAI fallback ON" if fallback_enabled() else "no cloud fallback"
    return local_stt.problem() or f"local faster-whisper, {local_stt.model_dir().name} ({fallback})"


def preload() -> threading.Thread | None:
    """Load the local model in the background so the first command is not delayed."""
    if provider_name() != "local" or local_stt.problem():
        return None

    def load() -> None:
        try:
            local_stt.engine.load()
        except TranscriptionError as exc:
            print(f"! {exc}")

    thread = threading.Thread(target=load, name="thor-stt-load", daemon=True)
    thread.start()
    return thread
