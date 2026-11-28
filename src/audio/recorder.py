"""Microphone capture with energy-based voice activity detection.

One call to `listen()` returns a single utterance: it waits for speech to start,
records until a trailing pause, and hands back 16 kHz mono audio ready for
Whisper. A fresh stream is opened per utterance so audio that arrived while Thor
was talking is discarded rather than transcribed as a new command.

Energy cannot tell speech from every noise: a loud enough fan, vacuum, or burst
of fast typing can still open a recording. The transcription gate in
src/speech/request_gate.py bounds what that costs.
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from src.diagnostics import log_stage

TARGET_RATE = 16_000


class MicrophoneError(Exception):
    pass


@dataclass
class VadConfig:
    frame_ms: int = 30
    # 90 ms. Measured on the real microphone, short replies such as "yes" and
    # "quit" stay above the threshold for little more than 150 ms, so requiring
    # 150 ms of consecutive loud frames missed them.
    start_frames: int = 3
    # Long enough for a natural pause inside a sentence.
    silence_ms: int = 1100
    # Includes the frames that triggered the start, so soft onsets survive.
    preroll_ms: int = 500
    # Starting needs the full threshold; once speaking, quieter syllables down to
    # this fraction of it still count, so a trailing voice is not cut off.
    release_ratio: float = 0.6
    min_speech_ms: int = 250
    max_utterance_s: float = 20.0
    calibration_ms: int = 800
    # Speech is several times louder than the room's noise ceiling, not its mean.
    threshold_mult: float = 2.5
    min_rms: float = 0.012
    # The floor is the 90th percentile of the last few seconds of quiet frames:
    # the same measure calibration uses. Old noise ages out of the window, so a
    # burst raises the floor only while it is recent, never permanently. Tracking
    # the mean instead let the threshold sink below the room's noise peaks.
    noise_window_ms: int = 3000
    # However noisy the room gets, the floor is never allowed past this multiple
    # of where it was first calibrated, so sustained noise cannot push the
    # threshold beyond the reach of normal speech.
    max_floor_ratio: float = 4.0
    # Absolute limit: ordinary speech on a laptop microphone must stay above it.
    max_threshold: float = 0.045
    # Frames actually above the threshold, not merely captured. A click opens a
    # recording that then runs on through the trailing pause; without this it
    # would look like a long enough utterance to send for transcription.
    min_voiced_ms: int = 150

    @classmethod
    def from_env(cls) -> "VadConfig":
        config = cls()
        for field_name in ("threshold_mult", "min_rms", "max_threshold", "silence_ms", "start_frames", "min_voiced_ms"):
            raw = os.getenv(f"VAD_{field_name.upper()}", "").strip()
            if raw:
                current = getattr(config, field_name)
                setattr(config, field_name, type(current)(raw))
        return config


class Recorder:
    def __init__(
        self,
        config: VadConfig | None = None,
        device: int | str | None = None,
        rate: int | None = None,
    ):
        self.config = config or VadConfig.from_env()
        self.device = device
        self._noise_floor: float | None = None
        self._floor_ceiling: float | None = None
        self._quiet_levels: deque[float] = deque(
            maxlen=max(10, self.config.noise_window_ms // self.config.frame_ms)
        )
        self.last_utterance: dict | None = None
        # Set by the caller to abandon a capture, e.g. when Thor starts speaking.
        self.should_stop = lambda: False
        self._rate = rate or self._pick_rate()
        try:
            name = sd.query_devices(self.device, "input")["name"]
        except Exception:
            name = "default"
        log_stage(1, f"device={self.device!r} name={name!r} rate={self._rate}")

    @property
    def threshold(self) -> float:
        floor = self._noise_floor if self._noise_floor is not None else self.config.min_rms
        return max(self.config.min_rms, min(self.config.max_threshold, floor * self.config.threshold_mult))

    def measure_noise(self, seconds: float = 1.0) -> float:
        """Sample the room and remember its noise ceiling. Returns that ceiling."""
        frame = max(1, int(self._rate * self.config.frame_ms / 1000))
        wanted = max(1, int(seconds * 1000 / self.config.frame_ms))
        levels = []
        for _, level in self._frames(frame):
            levels.append(level)
            if len(levels) >= wanted:
                break
        self._noise_floor = float(np.percentile(levels, 90))
        self._floor_ceiling = self._noise_floor * self.config.max_floor_ratio
        self._quiet_levels.extend(levels)
        return self._noise_floor

    def listen(self, timeout_s: float | None = None) -> np.ndarray | None:
        """Capture one utterance. Returns None if nobody spoke."""
        cfg = self.config
        frame = max(1, int(self._rate * cfg.frame_ms / 1000))
        preroll = deque(maxlen=max(1, cfg.preroll_ms // cfg.frame_ms))
        silence_limit = max(1, cfg.silence_ms // cfg.frame_ms)
        calibration_limit = max(1, cfg.calibration_ms // cfg.frame_ms)

        collected: list[np.ndarray] = []
        calibration: list[float] = []
        loud_run = quiet_run = elapsed_frames = voiced_frames = active_run = 0
        started = False
        levels: list[float] = []
        hit_limit = False
        max_level = 0.0
        trigger_threshold = 0.0
        self.last_utterance = None
        log_stage(2, f"opening stream (threshold={self.threshold:.4f})")

        for block, level in self._frames(frame):
            elapsed_frames += 1
            max_level = max(max_level, level)
            if self.should_stop():
                return None

            if self._noise_floor is None and len(calibration) < calibration_limit:
                calibration.append(level)
                preroll.append(block)  # keep it in case the user is already talking
                if len(calibration) == calibration_limit:
                    self._noise_floor = float(np.percentile(calibration, 90))
                    self._floor_ceiling = self._noise_floor * cfg.max_floor_ratio
                    self._quiet_levels.extend(calibration)
                    log_stage(1, f"calibrated noise floor={self._noise_floor:.4f}")
                continue

            loud = level > self.threshold
            if not started:
                preroll.append(block)
                loud_run = loud_run + 1 if loud else 0
                if not loud:
                    self._adapt_noise_floor(level)
                if loud_run >= cfg.start_frames:
                    started = True
                    voiced_frames = loud_run
                    trigger_threshold = self.threshold
                    log_stage(
                        5,
                        f"level={level:.4f} > threshold={self.threshold:.4f} "
                        f"after {loud_run} consecutive loud frames",
                    )
                    collected.extend(preroll)
                # Never time out in the middle of a possible word onset.
                elif loud_run == 0 and timeout_s and elapsed_frames * cfg.frame_ms / 1000 > timeout_s:
                    log_stage(4, f"no speech this cycle: max_rms={max_level:.4f}, threshold={self.threshold:.4f}")
                    return None
                continue

            collected.append(block)
            levels.append(level)
            active = level > trigger_threshold * cfg.release_ratio
            voiced_frames += 1 if active else 0
            # A lone spike of noise must not keep restarting the silence timer.
            active_run = active_run + 1 if active else 0
            quiet_run = 0 if active_run >= 2 else quiet_run + 1
            if quiet_run >= silence_limit:
                break
            if len(collected) * cfg.frame_ms / 1000 >= cfg.max_utterance_s:
                hit_limit = True
                break

        if not collected:
            log_stage(4, f"no speech this cycle: max_rms={max_level:.4f}, threshold={self.threshold:.4f}")
            return None
        if hit_limit:
            self._relearn_noise(levels)
        audio = np.concatenate(collected)
        log_stage(3, f"{len(audio)} samples captured ({len(audio) / self._rate * 1000:.0f} ms)")
        speech_ms = (len(audio) / self._rate) * 1000 - cfg.silence_ms
        voiced_ms = voiced_frames * cfg.frame_ms
        if speech_ms < cfg.min_speech_ms:
            log_stage(6, f"discarded: only {speech_ms:.0f} ms of speech (minimum {cfg.min_speech_ms} ms)")
            return None
        if voiced_ms < cfg.min_voiced_ms:
            log_stage(6, f"discarded: only {voiced_ms} ms above the threshold (minimum {cfg.min_voiced_ms} ms)")
            return None
        self.last_utterance = {
            "voiced_ms": voiced_ms,
            "peak": max_level,
            "threshold": trigger_threshold,
        }
        total_ms = len(audio) / self._rate * 1000
        log_stage(
            6,
            f"utterance complete: all {total_ms:.0f} ms go to transcription "
            f"({speech_ms:.0f} ms before the closing silence, {voiced_ms} ms voiced)",
        )
        return self._to_target_rate(audio)

    def _relearn_noise(self, levels: list[float]) -> None:
        """A recording that never ended means steady noise began. Raise the floor to
        its quieter level so the next recordings can end, within max_threshold."""
        floor = float(np.percentile(levels, 20))
        if floor <= (self._noise_floor or 0.0):
            return
        self._noise_floor = floor
        self._floor_ceiling = max(self._floor_ceiling or 0.0, floor)
        self._quiet_levels.clear()
        self._quiet_levels.append(floor)
        log_stage(4, f"recording hit the time limit; noise floor raised to {floor:.4f}")

    def _adapt_noise_floor(self, level: float) -> None:
        """Rolling 90th percentile of recent quiet frames, capped.

        Two earlier versions both failed in a real room. `max(level, floor * 0.995)`
        latched onto any single noisy frame and could lock speech out for the rest
        of the session. An exponential average of the level tracked the room's
        mean, so the threshold sank below its noise peaks and ambient sound was
        sent for transcription with nobody speaking.
        """
        self._quiet_levels.append(level)
        updated = float(np.percentile(self._quiet_levels, 90))
        if self._floor_ceiling is not None:
            updated = min(updated, self._floor_ceiling)
        self._noise_floor = updated

    def hears_speech(self, window_s: float = 0.5) -> bool:
        """True if someone is talking right now. Used for barge-in detection."""
        frame = max(1, int(self._rate * self.config.frame_ms / 1000))
        needed = self.config.start_frames
        loud_run = 0
        deadline = max(1, int(window_s * 1000 / self.config.frame_ms))
        for index, (_, level) in enumerate(self._frames(frame)):
            loud_run = loud_run + 1 if level > self.threshold else 0
            if loud_run >= needed:
                return True
            if index >= deadline:
                return False
        return False

    def _frames(self, frame: int):
        try:
            stream = sd.InputStream(
                samplerate=self._rate,
                blocksize=frame,
                device=self.device,
                channels=1,
                dtype="float32",
            )
        except Exception as exc:
            raise MicrophoneError(self._mic_hint(exc)) from exc
        with stream:
            while True:
                try:
                    block, _overflow = stream.read(frame)
                except Exception as exc:
                    raise MicrophoneError(self._mic_hint(exc)) from exc
                mono = block[:, 0] if block.ndim > 1 else block
                mono = np.ascontiguousarray(mono, dtype=np.float32)
                yield mono, float(math.sqrt(float(np.mean(mono**2)) + 1e-12))

    def _pick_rate(self) -> int:
        for rate in (TARGET_RATE, None):
            try:
                candidate = rate or int(
                    sd.query_devices(self.device, "input")["default_samplerate"]
                )
                sd.check_input_settings(device=self.device, samplerate=candidate, channels=1)
                return candidate
            except Exception:
                continue
        raise MicrophoneError(
            "No usable microphone was found. Check that one is plugged in and that "
            "Windows Settings > Privacy & security > Microphone allows desktop apps."
        )

    def _to_target_rate(self, audio: np.ndarray) -> np.ndarray:
        if self._rate == TARGET_RATE:
            return audio
        divisor = gcd(int(self._rate), TARGET_RATE)
        resampled = resample_poly(audio, TARGET_RATE // divisor, int(self._rate) // divisor)
        return np.asarray(resampled, dtype=np.float32)

    @staticmethod
    def _mic_hint(exc: Exception) -> str:
        text = str(exc).lower()
        if "permission" in text or "access" in text or "denied" in text:
            return (
                "Windows blocked microphone access. Allow it under Settings > "
                f"Privacy & security > Microphone, then restart Thor. ({exc})"
            )
        if "invalid device" in text or "no device" in text or "device unavailable" in text:
            return f"No microphone is available. Plug one in and restart Thor. ({exc})"
        return f"The microphone could not be read: {exc}"


def available_microphones() -> list[tuple[int, str]]:
    return [
        (index, device["name"])
        for index, device in enumerate(sd.query_devices())
        if device["max_input_channels"] > 0
    ]
