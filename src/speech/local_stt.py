"""Offline speech-to-text with faster-whisper on the CPU.

The model is loaded only from a local folder. Nothing here downloads: if the
package or any model file is missing, the caller gets an error naming the manual
setup command. Audio stays in memory and is never written to disk.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.diagnostics import log_stage
from src.speech.stt import VOCABULARY_HINT, Transcript, TranscriptionError, _judge

SAMPLE_RATE = 16_000
# Terms small.en mishears without extra weight ("Redis" became "reading").
HOTWORDS = "Redis ChatGPT"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "faster-whisper-small.en"

# tokenizer.json is required here because faster-whisper fetches one if it is absent.
REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json")

SETUP_COMMAND = (
    "venv\\Scripts\\python -c \"from faster_whisper import download_model; "
    "download_model('small.en', output_dir=r'models\\faster-whisper-small.en')\""
)


class LocalSTTUnavailable(TranscriptionError):
    """The package or the model is missing, or the model would not load."""


def model_dir() -> Path:
    configured = os.getenv("LOCAL_STT_MODEL_DIR", "").strip()
    if not configured:
        return DEFAULT_MODEL_DIR
    path = Path(configured).expanduser()
    return path if path.is_absolute() else DEFAULT_MODEL_DIR.parents[1] / path


def _threads() -> int:
    try:
        return max(1, int(os.getenv("LOCAL_STT_THREADS", "") or 4))
    except ValueError:
        return 4


def problem() -> str:
    """Why local transcription cannot run, or an empty string. Loads nothing."""
    if importlib.util.find_spec("faster_whisper") is None:
        return "faster-whisper is not installed. Run: venv\\Scripts\\pip install faster-whisper"
    missing = [name for name in REQUIRED_FILES if not (model_dir() / name).is_file()]
    if missing:
        return (
            f"The local speech model is incomplete or missing in {model_dir()} "
            f"({', '.join(missing)}). Download it once with: {SETUP_COMMAND}"
        )
    return ""


class LocalWhisper:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._model is not None:
                return self._model
            reason = problem()
            if reason:
                raise LocalSTTUnavailable(reason)
            try:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    str(model_dir()),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=_threads(),
                    local_files_only=True,
                )
            except Exception as exc:  # includes ImportError from a broken dependency and MemoryError
                raise LocalSTTUnavailable(
                    f"The local speech model could not be loaded: {type(exc).__name__}: {exc}"
                ) from exc
            return self._model

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Transcript:
        samples = _checked(audio, sample_rate)
        if samples.size == 0:
            return Transcript("", reason="no speech was recognised")
        model = self.load()
        log_stage(7, f"local model, {samples.size / SAMPLE_RATE:.1f} s of audio")
        try:
            segments, _info = model.transcribe(
                samples,
                language="en",
                beam_size=1,
                initial_prompt=VOCABULARY_HINT,
                hotwords=HOTWORDS,
                condition_on_previous_text=False,
                without_timestamps=True,
                vad_filter=True,
            )
            segments = list(segments)  # decoding happens while iterating
            text = " ".join(s.text.strip() for s in segments)
            transcript = _judge(SimpleNamespace(text=text, segments=segments))
        except Exception as exc:
            log_stage(8, f"local transcription failed: {type(exc).__name__}")
            raise TranscriptionError(f"Local transcription failed: {type(exc).__name__}: {exc}") from exc
        log_stage(8, f"text={transcript.text!r}, uncertain={transcript.uncertain}")
        return transcript


def _checked(audio, sample_rate: int) -> np.ndarray:
    if audio is None:
        return np.zeros(0, dtype=np.float32)
    try:
        samples = np.asarray(audio, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise TranscriptionError("The recorded audio is not usable.") from exc
    if sample_rate != SAMPLE_RATE or samples.ndim != 1 or not np.isfinite(samples).all():
        raise TranscriptionError("The recorded audio is not usable.")
    return samples


engine = LocalWhisper()
