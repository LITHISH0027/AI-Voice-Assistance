"""Text-to-speech over Windows SAPI, driven from a dedicated worker thread.

`say()` queues text and returns immediately, so the assistant stays responsive
while Thor is talking. The COM voice object is created and used on one thread
only, as SAPI requires, and `interrupt()` purges speech already in progress.
"""

from __future__ import annotations

import os
import queue
import threading

_ASYNC = 1
_PURGE_BEFORE_SPEAK = 2
_STOP = object()


class SpeechError(Exception):
    pass


class Speaker:
    """Speaks queued text aloud. Safe to call from any thread."""

    def __init__(self, voice_hint: str | None = None, rate: int | None = None):
        self._voice_hint = voice_hint if voice_hint is not None else os.getenv("TTS_VOICE", "")
        self._rate = rate if rate is not None else int(os.getenv("TTS_RATE", "1"))
        self._queue: queue.Queue = queue.Queue()
        self._speaking = threading.Event()
        self._interrupt = threading.Event()
        self._ready = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> "Speaker":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._run, name="thor-tts", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=15)
        if self._error is not None:
            raise SpeechError(
                f"Windows speech output could not be started, so Thor will print "
                f"instead of speaking. ({self._error})"
            )
        if not self._ready.is_set():
            raise SpeechError("Windows speech output did not start in time.")
        return self

    @property
    def speaking(self) -> bool:
        return self._speaking.is_set()

    def say(self, text: str) -> None:
        if text and text.strip():
            self._idle.clear()
            self._queue.put(text.strip())

    def interrupt(self) -> None:
        """Abandon anything queued and stop mid-sentence."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._speaking.is_set():
            self._interrupt.set()

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout=timeout)

    def shutdown(self, timeout: float = 5.0) -> None:
        if self._thread is None:
            return
        self._queue.put(_STOP)
        self._thread.join(timeout=timeout)
        self._thread = None

    def _run(self) -> None:
        import pythoncom
        import win32com.client

        try:
            pythoncom.CoInitialize()
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            voice.Rate = max(-10, min(10, self._rate))
            self._select_voice(voice)
        except Exception as exc:
            self._error = exc
            self._ready.set()
            return

        self._ready.set()
        try:
            while True:
                item = self._queue.get()
                if item is _STOP:
                    break
                self._interrupt.clear()
                self._speaking.set()
                try:
                    voice.Speak(item, _ASYNC)
                    while not voice.WaitUntilDone(100):
                        if self._interrupt.is_set():
                            voice.Speak("", _PURGE_BEFORE_SPEAK)
                            break
                except Exception:
                    pass  # a failed utterance must not kill the speech thread
                finally:
                    self._speaking.clear()
                    self._interrupt.clear()
                    if self._queue.empty():
                        self._idle.set()
        finally:
            self._idle.set()
            with_suppressed_com_errors(pythoncom.CoUninitialize)

    def _select_voice(self, voice) -> None:
        hint = (self._voice_hint or "").strip().lower()
        if not hint:
            return
        for token in voice.GetVoices():
            if hint in token.GetDescription().lower():
                voice.Voice = token
                return


class SilentSpeaker:
    """Stand-in used when speech output is unavailable or unwanted.

    It says nothing: the caller already prints every line it speaks.
    """

    speaking = False

    def start(self) -> "SilentSpeaker":
        return self

    def say(self, text: str) -> None:
        pass

    def interrupt(self) -> None:
        pass

    def wait_until_idle(self, timeout: float | None = None) -> bool:
        return True

    def shutdown(self, timeout: float = 5.0) -> None:
        pass


def with_suppressed_com_errors(fn) -> None:
    try:
        fn()
    except Exception:
        pass


def build_speaker() -> Speaker | SilentSpeaker:
    """A real speaker when SAPI works, otherwise one that prints."""
    try:
        return Speaker().start()
    except SpeechError as exc:
        print(f"! {exc}")
        return SilentSpeaker()
