"""End-to-end voice tests.

Speech is synthesized with Windows SAPI, transcribed by the real Whisper API, and
routed by the real router, so the whole speech path is exercised without anyone
having to talk to the machine.

    LIVE_VOICE_TESTS=1 python -m pytest tests/test_voice_live.py -v
    LIVE_AUDIO_TESTS=1 python -m pytest tests/test_voice_live.py -v -k microphone
"""

from __future__ import annotations

import numpy as np
import pytest

from src.assistant import Thor
from src.audio.recorder import Recorder, VadConfig
from src.commands.answering import AnswerError, answer
from src.commands.parser import Action
from src.commands.router import Intent, route
from src.speech.stt import TranscriptionError, transcribe, transcribe_wav
from src.speech.tts import SilentSpeaker
from tests.conftest import needs_audio_hardware, needs_openai, skip_if_no_api_credit


def hear(wav_bytes):
    try:
        return transcribe_wav(wav_bytes)
    except TranscriptionError as exc:
        skip_if_no_api_credit(exc)
        raise

SPOKEN_COMMANDS = [
    ("Open Chat GPT.", Intent.BROWSER, "chatgpt"),
    ("Open Gemini.", Intent.BROWSER, "gemini"),
    ("Open Claude.", Intent.BROWSER, "claude"),
    ("Open the AWS console.", Intent.BROWSER, "aws_console"),
    ("Open Visual Studio Code.", Intent.APP, "vscode"),
    ("Open Notepad.", Intent.APP, "notepad"),
    ("Open my project folder.", Intent.FOLDER, None),
    ("What is Redis?", Intent.QUESTION, None),
    ("Thor, stop listening.", Intent.SLEEP, None),
]


@needs_openai
@pytest.mark.parametrize("phrase, expected_intent, expected_key", SPOKEN_COMMANDS)
def test_spoken_command_is_heard_and_routed(render_speech, phrase, expected_intent, expected_key):
    wav = render_speech(phrase, name=phrase[:20].replace(" ", "_").replace("?", ""))
    transcript = hear(wav)
    assert transcript.text, f"Whisper heard nothing for {phrase!r}"
    print(f"\n  spoke {phrase!r} -> heard {transcript.text!r}")

    decision = route(transcript.text)
    assert decision.intent is expected_intent, f"{transcript.text!r} routed to {decision.intent}"
    if expected_key and decision.intent is Intent.BROWSER:
        assert decision.browser.site.key == expected_key
    if expected_key and decision.intent is Intent.APP:
        assert decision.app.key == expected_key


@needs_openai
def test_spoken_prompt_command_is_heard_and_staged(render_speech):
    phrase = "Go to Gemini and type: What is machine learning?"
    transcript = hear(render_speech(phrase, name="gemini_prompt"))
    print(f"\n  spoke {phrase!r} -> heard {transcript.text!r}")
    decision = route(transcript.text)
    assert decision.intent is Intent.BROWSER
    assert decision.browser.action is Action.TYPE_PROMPT
    assert "machine learning" in decision.browser.prompt.lower()


@needs_openai
def test_silence_is_not_turned_into_a_command():
    """Whisper must not invent a command from silence."""
    try:
        transcript = transcribe(np.zeros(16_000, dtype=np.float32))
    except TranscriptionError as exc:
        skip_if_no_api_credit(exc)
        raise
    assert not transcript.text or transcript.uncertain, f"silence became {transcript.text!r}"


@needs_openai
def test_general_question_is_answered_briefly_enough_to_speak():
    try:
        reply = answer("What is Redis?")
    except AnswerError as exc:
        skip_if_no_api_credit(exc)
        raise
    print(f"\n  answer: {reply}")
    assert reply
    assert len(reply) < 500, "spoken answers must stay short"
    assert "#" not in reply and "*" not in reply, "spoken answers must not contain markdown"


@needs_openai
def test_spoken_question_flows_through_to_a_spoken_answer(render_speech, capsys):
    """Microphone audio in, Thor's spoken reply out, with no side effects."""
    transcript = hear(render_speech("What is Redis?", name="what_is_redis"))
    thor = Thor(chrome=_UnusedChrome(), speaker=SilentSpeaker(), voice=False)
    assert thor.handle(transcript.text) is True
    output = capsys.readouterr().out
    assert "Thor:" in output
    assert "redis" in output.lower()


@needs_openai
def test_sleep_command_ends_the_conversation(render_speech):
    transcript = hear(render_speech("Thor, stop listening.", name="sleep"))
    thor = Thor(chrome=_UnusedChrome(), speaker=SilentSpeaker(), voice=False)
    assert thor.handle(transcript.text) is False


@needs_audio_hardware
def test_microphone_opens_and_calibrates_above_the_room_noise():
    """Whether the room is quiet or noisy, the speech threshold must clear its noise."""
    recorder = Recorder()
    ceiling = recorder.measure_noise(seconds=1.5)
    print(f"\n  room noise ceiling {ceiling:.4f}, speech threshold {recorder.threshold:.4f}")
    assert ceiling > 0, "the microphone returned pure digital silence"
    assert recorder.threshold > ceiling


class _UnusedChrome:
    """Fails loudly if a test unexpectedly reaches the browser."""

    def __getattr__(self, name):
        raise AssertionError(f"the browser should not be touched here (called {name})")
