"""Local speech-to-text with the model mocked: no microphone, download, or network."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.assistant import Thor
from src.speech import local_stt, provider
from src.speech.local_stt import LocalSTTUnavailable, LocalWhisper
from src.speech.stt import Transcript, TranscriptionError
from src.speech.tts import SilentSpeaker

AUDIO = np.full(16_000, 0.1, dtype=np.float32)


def segment(text, logprob=-0.2, no_speech=0.05):
    return SimpleNamespace(text=text, avg_logprob=logprob, no_speech_prob=no_speech)


class FakeModel:
    segments = [segment(" Open Notepad.")]
    error: Exception | None = None
    created: list = []
    calls: list = []

    def __init__(self, path, **kwargs):
        FakeModel.created.append((path, kwargs))

    def transcribe(self, audio, **kwargs):
        FakeModel.calls.append((audio, kwargs))
        if FakeModel.error:
            raise FakeModel.error
        return iter(FakeModel.segments), None


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("STT_PROVIDER", "STT_FALLBACK", "LOCAL_STT_MODEL_DIR", "LOCAL_STT_THREADS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(local_stt, "engine", LocalWhisper())


@pytest.fixture
def model_folder(tmp_path, monkeypatch):
    for name in local_stt.REQUIRED_FILES:
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.setenv("LOCAL_STT_MODEL_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def fake_whisper(monkeypatch, model_folder):
    FakeModel.segments, FakeModel.error = [segment(" Open Notepad.")], None
    FakeModel.created, FakeModel.calls = [], []
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setattr(local_stt.importlib.util, "find_spec", lambda name: object())
    return FakeModel


@pytest.fixture
def openai_calls(monkeypatch):
    calls = []
    monkeypatch.setattr("src.speech.stt.transcribe", lambda audio: calls.append(1) or Transcript("from cloud"))
    return calls


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("STT_PROVIDER", "local")


def test_successful_local_transcription(fake_whisper, local, openai_calls, model_folder):
    result = provider.transcribe(AUDIO)
    assert result.text == "Open Notepad." and not result.uncertain
    path, options = fake_whisper.created[0]
    assert path == str(model_folder)
    assert options == {"device": "cpu", "compute_type": "int8", "cpu_threads": 4, "local_files_only": True}
    assert fake_whisper.calls[0][1]["vad_filter"] is True
    assert fake_whisper.calls[0][1]["hotwords"] == "Redis ChatGPT"
    assert not openai_calls


def test_model_is_loaded_once(fake_whisper, local):
    provider.transcribe(AUDIO)
    provider.transcribe(AUDIO)
    assert len(fake_whisper.created) == 1


def test_low_confidence_is_marked_uncertain(fake_whisper, local):
    fake_whisper.segments = [segment("open shat", logprob=-1.5)]
    assert provider.transcribe(AUDIO).uncertain


@pytest.mark.parametrize("audio", [None, np.zeros(0, dtype=np.float32)])
def test_empty_audio_returns_nothing_without_loading(fake_whisper, local, audio):
    assert not provider.transcribe(audio).text
    assert not fake_whisper.created


@pytest.mark.parametrize(
    "audio", [np.zeros((10, 2), dtype=np.float32), np.array([np.nan], dtype=np.float32), ["words"]]
)
def test_invalid_audio_is_refused(fake_whisper, local, audio):
    with pytest.raises(TranscriptionError, match="not usable"):
        provider.transcribe(audio)


def test_silence_with_no_segments_is_empty(fake_whisper, local):
    fake_whisper.segments = []
    assert not provider.transcribe(AUDIO).text


@pytest.mark.parametrize("missing", local_stt.REQUIRED_FILES)
def test_incomplete_model_folder_is_never_loaded(fake_whisper, local, model_folder, missing, monkeypatch):
    (model_folder / "other").mkdir()
    for name in local_stt.REQUIRED_FILES:
        if name != missing:
            (model_folder / "other" / name).write_bytes(b"x")
    monkeypatch.setenv("LOCAL_STT_MODEL_DIR", str(model_folder / "other"))
    with pytest.raises(LocalSTTUnavailable, match="download_model"):
        provider.transcribe(AUDIO)
    assert not fake_whisper.created
    assert provider.preload() is None


def test_missing_dependency_is_explained(local, model_folder, monkeypatch, openai_calls):
    monkeypatch.setattr(local_stt.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(LocalSTTUnavailable, match="not installed"):
        provider.transcribe(AUDIO)
    assert not openai_calls


def test_load_failure_is_wrapped(fake_whisper, local, monkeypatch):
    def broken(*_a, **_k):
        raise MemoryError("out of memory")

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=broken))
    with pytest.raises(LocalSTTUnavailable, match="could not be loaded"):
        provider.transcribe(AUDIO)


def test_transcription_exception_is_wrapped(fake_whisper, local, openai_calls):
    fake_whisper.error = RuntimeError("decoder blew up")
    with pytest.raises(TranscriptionError, match="decoder blew up"):
        provider.transcribe(AUDIO)
    assert not openai_calls


def test_voice_thread_survives_a_local_failure(fake_whisper, local, capsys):
    class Recorder:
        def listen(self, timeout_s=None):
            return AUDIO

    fake_whisper.error = RuntimeError("boom")
    thor = Thor(chrome=object(), speaker=SilentSpeaker(), recorder=Recorder(), voice=True)
    assert thor._listen_once(timeout_s=1) is None
    assert "Local transcription failed" in capsys.readouterr().out


@pytest.mark.parametrize("when", ["starts speaking mid-capture", "was already speaking"])
def test_thor_never_transcribes_its_own_voice(monkeypatch, capsys, when):
    """Regression: a slow reply began while the microphone was open, and Thor
    transcribed its own answer and replied to itself."""

    class Speaker(SilentSpeaker):
        idle = True

        def wait_until_idle(self, timeout=None):
            return self.idle

    speaker = Speaker()

    class Recorder:
        def listen(self, timeout_s=None):
            if when == "was already speaking":
                speaker.idle = True  # finishes during the capture
            else:
                thor.say("Redis is a data store.")
            return AUDIO

    if when == "was already speaking":
        speaker.idle = False
    sent = []
    monkeypatch.setattr("src.assistant.transcribe", lambda a: sent.append(a) or Transcript("echo"))
    thor = Thor(chrome=object(), speaker=speaker, recorder=Recorder(), voice=True)
    assert thor._listen_once(timeout_s=1) is None
    assert not sent
    assert "while I was speaking" in capsys.readouterr().out


def test_openai_stays_the_default(openai_calls):
    assert provider.transcribe(AUDIO).text == "from cloud"


def test_fallback_is_off_unless_configured(fake_whisper, local, openai_calls, monkeypatch):
    fake_whisper.error = RuntimeError("boom")
    with pytest.raises(TranscriptionError):
        provider.transcribe(AUDIO)
    assert not openai_calls
    monkeypatch.setenv("STT_FALLBACK", "openai")
    assert provider.transcribe(AUDIO).text == "from cloud"
    assert len(openai_calls) == 1


def test_a_misspelled_provider_does_not_call_the_cloud(monkeypatch, openai_calls):
    monkeypatch.setenv("STT_PROVIDER", "locl")
    with pytest.raises(TranscriptionError, match="not recognised"):
        provider.transcribe(AUDIO)
    assert not openai_calls


def test_preload_loads_in_the_background(fake_whisper, local):
    thread = provider.preload()
    thread.join(5)
    assert len(fake_whisper.created) == 1


def test_typed_input_does_not_depend_on_speech_to_text(local, monkeypatch):
    opened = []
    monkeypatch.setattr("src.assistant.launch", lambda app: opened.append(app.key) or app.name)
    lines = iter(["Open Notepad.", "quit"])
    def fake_input(prompt=""):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)
    assert Thor(chrome=object(), speaker=SilentSpeaker()).run() == 0
    assert opened == ["notepad"]
