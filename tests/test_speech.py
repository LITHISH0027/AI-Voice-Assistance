import io
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from src.speech.stt import TranscriptionError, Transcript, _judge, encode_wav, transcribe_wav
from src.speech.tts import SilentSpeaker, Speaker
from tests.conftest import needs_audio_hardware


def _result(text, **segment):
    return SimpleNamespace(text=text, segments=[segment] if segment else [])


def test_encode_wav_is_readable_16_bit_mono():
    tone = (np.sin(np.linspace(0, 400, 16_000)) * 0.5).astype(np.float32)
    rate, samples = wavfile.read(io.BytesIO(encode_wav(tone, 16_000)))
    assert rate == 16_000
    assert samples.dtype == np.int16
    assert samples.shape == (16_000,)


def test_encode_wav_clips_rather_than_wrapping():
    _, samples = wavfile.read(io.BytesIO(encode_wav(np.array([5.0, -5.0], dtype=np.float32))))
    assert samples.max() <= 32767 and samples.min() >= -32767
    assert samples[0] > 0 and samples[1] < 0


def test_empty_transcription_is_reported_as_no_speech():
    judged = _judge(_result("   "))
    assert not judged
    assert "no speech" in judged.reason
    assert not judged.uncertain


def test_background_noise_is_flagged_uncertain():
    judged = _judge(_result("mm hmm", no_speech_prob=0.9, avg_logprob=-0.2))
    assert judged.uncertain
    assert "background noise" in judged.reason


def test_low_confidence_is_flagged_uncertain():
    judged = _judge(_result("open shat jipity", no_speech_prob=0.1, avg_logprob=-1.4))
    assert judged.uncertain


def test_confident_transcription_passes_through():
    judged = _judge(_result("Open ChatGPT", no_speech_prob=0.01, avg_logprob=-0.15))
    assert judged and not judged.uncertain
    assert judged.text == "Open ChatGPT"


def test_transcript_truthiness():
    assert Transcript("hello")
    assert not Transcript("")


def test_missing_api_key_is_explained(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(TranscriptionError, match="OPENAI_API_KEY"):
        transcribe_wav(b"RIFF")


def test_silent_speaker_says_nothing_and_never_blocks(capsys):
    """Thor prints every line it speaks, so the stand-in must not echo it."""
    speaker = SilentSpeaker().start()
    speaker.say("hello")
    speaker.interrupt()
    assert speaker.wait_until_idle() is True
    assert not speaker.speaking
    assert capsys.readouterr().out == ""
    speaker.shutdown()


@needs_audio_hardware
def test_speaker_speaks_then_reports_idle():
    speaker = Speaker(rate=3).start()
    try:
        speaker.say("Test.")
        assert speaker.wait_until_idle(timeout=20)
        assert not speaker.speaking
    finally:
        speaker.shutdown()


@needs_audio_hardware
def test_interrupt_cuts_speech_short():
    """A long utterance must stop promptly when interrupted, not run to the end."""
    long_text = "This is a deliberately long sentence that Thor would take many seconds to finish saying out loud. " * 3
    speaker = Speaker(rate=0).start()
    try:
        started = time.monotonic()
        speaker.say(long_text)
        while not speaker.speaking and time.monotonic() - started < 10:
            time.sleep(0.02)
        assert speaker.speaking, "speech never started"

        speaker.interrupt()
        assert speaker.wait_until_idle(timeout=5), "speech did not stop after interrupt"
        assert time.monotonic() - started < 6, "interrupt did not shorten the utterance"
        assert not speaker.speaking
    finally:
        speaker.shutdown()


@needs_audio_hardware
def test_interrupt_also_drops_queued_speech():
    speaker = Speaker(rate=5).start()
    try:
        for index in range(5):
            speaker.say(f"Queued sentence number {index}, which should never be reached.")
        time.sleep(0.3)
        speaker.interrupt()
        assert speaker.wait_until_idle(timeout=6)
    finally:
        speaker.shutdown()
