"""Utterances must be captured whole: short words, pauses, noise, long speech.

Frames are scripted so each case is the same on any machine.
"""

from __future__ import annotations

import numpy as np

from src.assistant import Thor
from src.audio.recorder import TARGET_RATE, Recorder, VadConfig
from src.speech.tts import SilentSpeaker

MS = 30
QUIET, SPEECH, SOFT = 0.004, 0.08, 0.009


def frames(level: float, ms: int) -> list[float]:
    return [level] * (ms // MS)


class Scripted(Recorder):
    """Each frame is a constant block whose RMS is exactly the scripted level."""

    def __init__(self, levels, **config):
        super().__init__(config=VadConfig(**config), rate=TARGET_RATE)
        self._noise_floor, self._floor_ceiling = QUIET, QUIET * self.config.max_floor_ratio
        self._quiet_levels.extend([QUIET] * 50)
        self.levels = list(levels)
        self.consumed = 0

    def _frames(self, frame):
        for level in self.levels:
            self.consumed += 1
            yield np.full(frame, level, dtype=np.float32), level


def seconds(audio) -> float:
    return len(audio) / TARGET_RATE


def captured_frames(audio, level) -> int:
    return int(np.isclose(audio, level).sum() // (TARGET_RATE * MS // 1000))


# --------------------------------------------------------------- short words


def test_a_short_word_is_captured_with_audio_from_before_it():
    audio = Scripted(frames(QUIET, 900) + frames(SPEECH, 210) + frames(QUIET, 1500)).listen()
    assert audio is not None
    assert captured_frames(audio, SPEECH) == 7
    onset = np.argmax(np.isclose(audio, SPEECH)) / TARGET_RATE
    assert onset >= 0.38, "pre-roll before the word is too short"


def test_a_click_is_still_discarded():
    assert Scripted(frames(QUIET, 900) + frames(SPEECH, 90) + frames(QUIET, 1500)).listen() is None


# -------------------------------------------------- pauses and soft endings


def test_a_natural_pause_does_not_split_a_sentence():
    first, second = frames(SPEECH, 900), frames(SPEECH, 1200)
    audio = Scripted(frames(QUIET, 900) + first + frames(QUIET, 990) + second + frames(QUIET, 1800)).listen()
    assert captured_frames(audio, SPEECH) == len(first) + len(second)


def test_a_voice_trailing_off_below_the_start_threshold_is_kept():
    soft = frames(SOFT, 1800)  # under the 0.012 start threshold, above 60% of it
    audio = Scripted(frames(QUIET, 900) + frames(SPEECH, 900) + soft + frames(QUIET, 1800)).listen()
    assert captured_frames(audio, SOFT) == len(soft)


def test_a_long_utterance_is_captured_completely():
    speech = (frames(SPEECH, 600) + frames(QUIET, 150)) * 10
    audio = Scripted(frames(QUIET, 900) + speech + frames(QUIET, 1800)).listen()
    assert captured_frames(audio, SPEECH) == 200
    assert seconds(audio) >= 7.5


# -------------------------------------------------------------------- noise


def test_room_noise_alone_opens_nothing():
    noise = ([0.003] * 17 + [0.011] * 3) * 10
    assert Scripted(noise).listen(timeout_s=5) is None


def test_stray_noise_spikes_do_not_hold_a_recording_open():
    spikes = (frames(QUIET, 270) + frames(SOFT, 30)) * 40  # 12 s with a spike every 0.3 s
    audio = Scripted(frames(QUIET, 900) + frames(SPEECH, 600) + spikes).listen()
    assert seconds(audio) < 2.8


def test_steady_noise_is_learned_after_one_time_limit():
    fan = 0.02
    recorder = Scripted(frames(fan, 6000), max_utterance_s=3.0)
    recorder.listen()  # hits the limit and learns the fan
    assert recorder.threshold * recorder.config.release_ratio > fan
    assert recorder.listen(timeout_s=2) is None


def test_the_threshold_can_never_pass_the_cap():
    recorder = Scripted([])
    for _ in range(10):
        level = recorder.threshold * 0.9
        for _ in range(100):
            recorder._adapt_noise_floor(level)
    assert recorder.threshold <= recorder.config.max_threshold


# ------------------------------------------------------- not losing the start


def test_the_idle_timeout_never_fires_in_the_middle_of_a_word_onset():
    recorder = Scripted(frames(QUIET, 990) + frames(SPEECH, 900) + frames(QUIET, 1500))
    audio = recorder.listen(timeout_s=1.0)
    assert audio is not None and captured_frames(audio, SPEECH) == 30


def test_speech_during_first_calibration_keeps_its_start():
    recorder = Scripted(frames(SPEECH, 1800) + frames(QUIET, 1500))
    recorder._noise_floor = None
    recorder._quiet_levels.clear()
    audio = recorder.listen()
    assert audio is not None and captured_frames(audio, SPEECH) >= 40


def test_capture_is_abandoned_when_asked():
    recorder = Scripted(frames(QUIET, 3000))
    recorder.should_stop = lambda: recorder.consumed > 5
    assert recorder.listen() is None
    assert recorder.consumed == 6


def test_thor_keeps_the_mic_open_and_stops_it_when_it_speaks():
    seen = {}

    class Mic:
        def listen(self, timeout_s=None):
            seen["before"] = self.should_stop()
            thor.say("hello")
            seen["after"] = self.should_stop()
            return None

    thor = Thor(chrome=object(), speaker=SilentSpeaker(), recorder=Mic(), voice=True)
    thor._listen_once(timeout_s=1)
    assert seen == {"before": False, "after": True}
