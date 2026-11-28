import os

import pytest
from dotenv import load_dotenv

load_dotenv()

_SSFM_CREATE_FOR_WRITE = 3


def _enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes")


needs_openai = pytest.mark.skipif(
    not _enabled("LIVE_VOICE_TESTS"),
    reason="set LIVE_VOICE_TESTS=1 to run tests that call the OpenAI API",
)

needs_audio_hardware = pytest.mark.skipif(
    not _enabled("LIVE_AUDIO_TESTS"),
    reason="set LIVE_AUDIO_TESTS=1 to run tests that use the real microphone or speakers",
)


@pytest.fixture(autouse=True)
def no_real_local_model(monkeypatch):
    """The offline suite behaves as if Ollama is stopped unless a test fakes it."""
    if _enabled("LIVE_VOICE_TESTS"):
        return

    def refused(*_args, **_kwargs):
        raise ConnectionRefusedError("Ollama is disabled in tests")

    monkeypatch.setattr("src.llm.client._open", refused)


def skip_if_no_api_credit(exc: Exception) -> None:
    """Billing problems are not test failures, but they must not pass silently."""
    text = str(exc).lower()
    if "credit" in text or "rate limit" in text or "quota" in text:
        pytest.skip(f"OpenAI API unusable, so the speech path cannot be verified: {exc}")


@pytest.fixture(scope="session")
def render_speech(tmp_path_factory):
    """Render text to a WAV with Windows SAPI, giving tests real speech audio."""
    directory = tmp_path_factory.mktemp("spoken")

    def render_once(text: str, path) -> None:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        try:
            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            stream.Open(str(path), _SSFM_CREATE_FOR_WRITE)
            try:
                voice = win32com.client.Dispatch("SAPI.SpVoice")
                voice.AudioOutputStream = stream
                voice.Speak(text)
            finally:
                stream.Close()
        finally:
            pythoncom.CoUninitialize()

    def render(text: str, name: str = "utterance") -> bytes:
        import pywintypes

        path = directory / f"{name}.wav"
        try:
            render_once(text, path)
        except pywintypes.com_error:
            render_once(text, path)  # SAPI occasionally fails a render under load
        return path.read_bytes()

    return render
