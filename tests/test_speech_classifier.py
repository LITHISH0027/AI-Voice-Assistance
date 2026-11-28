"""Voice activity detection with real speech audio rendered by Windows SAPI.

Genuine speech, not white-noise stand-ins, goes through the real start/stop
logic with the default settings, including the one-word replies ("yes", "no",
"quit") that confirmations depend on.
"""

from __future__ import annotations

import io
import math
from math import gcd

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import resample_poly

from src.audio.recorder import TARGET_RATE, Recorder, VadConfig

FRAME = int(TARGET_RATE * 0.03)
BACKGROUND = 0.002


def background(seconds: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, BACKGROUND, int(TARGET_RATE * seconds)).astype(np.float32)


def as_16k(wav_bytes: bytes) -> np.ndarray:
    rate, samples = wavfile.read(io.BytesIO(wav_bytes))
    audio = samples.astype(np.float32) / 32768.0
    if audio.ndim > 1:
        audio = audio[:, 0]
    divisor = gcd(rate, TARGET_RATE)
    return resample_poly(audio, TARGET_RATE // divisor, rate // divisor).astype(np.float32)


class AudioRecorder(Recorder):
    """Plays a fixed signal through the real VAD, frame by frame."""

    def __init__(self, signal: np.ndarray, config: VadConfig | None = None):
        super().__init__(config=config or VadConfig(), rate=TARGET_RATE)
        self.signal = signal

    def _frames(self, frame: int):
        for start in range(0, len(self.signal) - frame + 1, frame):
            block = np.ascontiguousarray(self.signal[start : start + frame])
            yield block, float(math.sqrt(float(np.mean(block**2)) + 1e-12))


@pytest.fixture(scope="module")
def spoken(render_speech):
    cache = {}

    def get(text: str) -> np.ndarray:
        if text not in cache:
            cache[text] = as_16k(render_speech(text, name=text.strip(".,").replace(" ", "_")))
        return cache[text]

    return get


@pytest.mark.parametrize("phrase", ["Yes.", "No.", "Quit.", "Open Notepad.", "Thor, stop listening."])
def test_real_speech_is_captured_including_one_word_replies(spoken, phrase):
    signal = np.concatenate([background(1.0), spoken(phrase), background(1.2, seed=1)])
    recorder = AudioRecorder(signal)
    assert recorder.listen() is not None, f"{phrase!r} was not detected"


def test_one_word_replies_were_missed_with_the_old_start_rule(spoken):
    """Before: five consecutive loud frames (150 ms) were needed to start."""
    missed = 0
    for phrase in ("Yes.", "No.", "Quit."):
        signal = np.concatenate([background(1.0), spoken(phrase), background(1.2, seed=1)])
        if AudioRecorder(signal, config=VadConfig(start_frames=5, min_voiced_ms=200)).listen() is None:
            missed += 1
    assert missed > 0


def test_silence_alone_opens_no_recording():
    assert AudioRecorder(background(4.0)).listen(timeout_s=3.5) is None


def test_speech_after_a_noise_burst_is_still_captured(spoken):
    burst = np.random.default_rng(6).normal(0, 0.2, int(TARGET_RATE * 0.4)).astype(np.float32)
    signal = np.concatenate(
        [background(1.0), burst, background(0.5, seed=7), spoken("Open Notepad."), background(1.2, seed=8)]
    )
    recorder = AudioRecorder(signal)
    assert recorder.listen() is not None
