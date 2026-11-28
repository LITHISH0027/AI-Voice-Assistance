"""Deterministic voice activity detection tests.

Frames are fed in directly instead of coming from a microphone, so the start and
stop decisions are tested the same way on any machine, in any room.
tests/test_speech_classifier.py runs real synthesized speech through the same logic.
"""

from __future__ import annotations

import math

import numpy as np

from src.audio.recorder import TARGET_RATE, Recorder, VadConfig

CONFIG = VadConfig(
    frame_ms=30,
    start_frames=3,
    silence_ms=150,
    preroll_ms=60,
    min_speech_ms=90,
    calibration_ms=150,
    threshold_mult=2.5,
    min_rms=0.01,
)


class ScriptedRecorder(Recorder):
    """A recorder whose audio comes from a fixed list of frame amplitudes."""

    def __init__(self, amplitudes, config=CONFIG):
        super().__init__(config=config, rate=TARGET_RATE)
        self.amplitudes = list(amplitudes)

    def _frames(self, frame: int):
        rng = np.random.default_rng(0)
        for amplitude in self.amplitudes:
            block = (rng.normal(0, amplitude, frame)).astype(np.float32)
            yield block, float(math.sqrt(float(np.mean(block**2)) + 1e-12))


def frames(amplitude: float, milliseconds: int) -> list[float]:
    return [amplitude] * (milliseconds // CONFIG.frame_ms)


QUIET = 0.003
LOUD = 0.2


def test_calibration_sets_a_threshold_above_the_noise():
    recorder = ScriptedRecorder(frames(QUIET, 300) + frames(QUIET, 300))
    recorder.listen(timeout_s=0.3)
    assert recorder._noise_floor is not None
    assert recorder.threshold > recorder._noise_floor


def test_silence_alone_produces_no_utterance():
    recorder = ScriptedRecorder(frames(QUIET, 3_000))
    assert recorder.listen(timeout_s=1.0) is None


def test_speech_after_silence_is_captured():
    recorder = ScriptedRecorder(
        frames(QUIET, 300) + frames(QUIET, 300) + frames(LOUD, 600) + frames(QUIET, 600)
    )
    audio = recorder.listen()
    assert audio is not None
    assert len(audio) > TARGET_RATE * 0.4


def test_capture_stops_after_the_trailing_pause():
    recorder = ScriptedRecorder(
        frames(QUIET, 300) + frames(LOUD, 300) + frames(QUIET, 900) + frames(LOUD, 900)
    )
    audio = recorder.listen()
    # Only the first burst plus its trailing pause, never the later speech.
    assert audio is not None
    assert len(audio) < TARGET_RATE * 1.0


def test_a_single_loud_click_is_not_treated_as_speech():
    """One spike must not open the microphone; start_frames must be sustained."""
    recorder = ScriptedRecorder(
        frames(QUIET, 300) + frames(LOUD, 30) + frames(QUIET, 2_000)
    )
    assert recorder.listen(timeout_s=1.5) is None


def test_very_short_speech_is_rejected_as_noise():
    recorder = ScriptedRecorder(
        frames(QUIET, 300) + frames(LOUD, 90) + frames(QUIET, 600)
    )
    assert recorder.listen() is None


def test_preroll_keeps_the_start_of_the_word():
    with_preroll = ScriptedRecorder(frames(QUIET, 300) + frames(LOUD, 600) + frames(QUIET, 300))
    audio = with_preroll.listen()
    assert audio is not None
    # Captured audio exceeds the loud run alone, so the pre-trigger frames survived.
    assert len(audio) > TARGET_RATE * 0.6


def test_long_speech_is_cut_at_the_maximum_length():
    config = VadConfig(**{**CONFIG.__dict__, "max_utterance_s": 0.5})
    recorder = ScriptedRecorder(frames(QUIET, 300) + frames(LOUD, 5_000), config=config)
    audio = recorder.listen()
    assert audio is not None
    assert len(audio) <= TARGET_RATE * 0.7


def test_a_noise_burst_raises_the_threshold_only_while_it_is_recent():
    """A burst may raise the threshold while it is in the noise window, but once
    it ages out, speech at the pre-burst level must be detected again."""
    quiet, noise_burst, speech = 0.003, 0.006, 0.012
    window_ms = CONFIG.noise_window_ms

    recorder = ScriptedRecorder(
        frames(quiet, 150)  # calibration
        + frames(noise_burst, 600)  # below the threshold, so it feeds the floor
        + frames(quiet, window_ms + 300)  # long enough for the burst to age out
        + frames(speech, 300)
        + frames(quiet, 200)
    )
    audio = recorder.listen()
    assert audio is not None, "speech was not detected once the burst had aged out"
    assert recorder.threshold < speech


ROOM_NOISE = ([0.003] * 17 + [0.012] * 3) * 10  # 15% of frames are noise peaks


def test_threshold_sits_above_the_rooms_noise_peaks():
    """Regression: tracking the room's mean let the threshold sink below its
    noise peaks (mean 0.0044 x 2.5 = 0.011 < 0.012), so ambient sound opened
    recordings with nobody speaking. Once the window has seen the room, the
    threshold must clear the peaks."""
    config = VadConfig(**{**CONFIG.__dict__, "min_rms": 0.005})
    recorder = Recorder(config=config, rate=TARGET_RATE)
    recorder._noise_floor = 0.003
    for level in ROOM_NOISE:
        recorder._adapt_noise_floor(level)
    assert recorder.threshold > max(ROOM_NOISE)


def test_threshold_falls_back_once_the_room_quietens():
    config = VadConfig(**{**CONFIG.__dict__, "min_rms": 0.005})
    recorder = Recorder(config=config, rate=TARGET_RATE)
    recorder._noise_floor = 0.003
    for level in ROOM_NOISE + [0.003] * (config.noise_window_ms // config.frame_ms):
        recorder._adapt_noise_floor(level)
    assert recorder.threshold < 0.012


def test_a_click_followed_by_silence_is_not_an_utterance():
    """A short loud click opens a recording that runs on through the trailing
    pause. With the default 300 ms preroll and 800 ms pause, a 90 ms click used to
    look like a 280 ms utterance and was sent for transcription."""
    recorder = ScriptedRecorder(CLICK_THEN_SILENCE, config=VadConfig())
    assert recorder.listen() is None


def test_that_click_was_sent_before_the_voiced_duration_check():
    recorder = ScriptedRecorder(CLICK_THEN_SILENCE, config=VadConfig(min_voiced_ms=0))
    assert recorder.listen() is not None


# 800 ms calibration, then enough quiet to fill the 300 ms preroll, as in a
# session that has been listening for a while.
CLICK_THEN_SILENCE = frames(QUIET, 1_500) + frames(LOUD, 90) + frames(QUIET, 1_200)


def test_noise_floor_is_capped_against_sustained_loud_ambience():
    """Even noise that never lets up must not push the floor past max_floor_ratio."""
    config = VadConfig(**{**CONFIG.__dict__, "max_floor_ratio": 4.0})
    recorder = ScriptedRecorder(frames(QUIET, 300), config=config)
    recorder.listen(timeout_s=0.3)  # calibrates _noise_floor and _floor_ceiling
    for _ in range(200):
        recorder._adapt_noise_floor(0.02)  # relentless loud ambience, never quiet
    assert recorder._noise_floor <= recorder._floor_ceiling


def test_resampling_targets_the_whisper_rate():
    recorder = Recorder(config=CONFIG, rate=48_000)
    noise = np.random.default_rng(1).normal(0, 0.1, 4_800).astype(np.float32)
    assert len(recorder._to_target_rate(noise)) == 1_600
    assert recorder._to_target_rate(noise).dtype == np.float32
