"""Thor.run() must accept speech and typed lines at the same time, with neither
blocking the other, and route both through the same handler.
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np

from src.assistant import Thor
from src.speech.tts import SilentSpeaker

SPEECH = np.zeros(16_000, dtype=np.float32)


class ScriptedRecorder:
    """Produces each queued utterance once, then stays silent."""

    def __init__(self, *utterances, delay: float = 0.0):
        self.queue = list(utterances)
        self.delay = delay

    def listen(self, timeout_s=None):
        if self.delay:
            time.sleep(self.delay)
        if self.queue:
            return self.queue.pop(0)
        time.sleep(min(timeout_s or 0.05, 0.05))
        return None

    def hears_speech(self, window_s=0.5):
        return False


class LineFeedStdin:
    """Stands in for stdin: input() pulls lines from a queue instead of a tty."""

    def __init__(self, *lines, delay: float = 0.0):
        self.lines = queue.Queue()
        for line in lines:
            self.lines.put(line)
        self.delay = delay

    def __call__(self, prompt: str = "") -> str:
        if self.delay:
            time.sleep(self.delay)
        try:
            return self.lines.get(timeout=5)
        except queue.Empty:
            raise EOFError


class NoBrowser:
    def __getattr__(self, name):
        raise AssertionError(f"the browser should not be reached (called {name})")


def run_thor(monkeypatch, recorder, stdin_lines, transcript_text="open chrome"):
    monkeypatch.setattr("builtins.input", stdin_lines)
    monkeypatch.setattr(
        "src.assistant.transcribe",
        lambda *_a, **_k: __import__("src.speech.stt", fromlist=["Transcript"]).Transcript(transcript_text),
    )
    thor = Thor(chrome=NoBrowser(), speaker=SilentSpeaker(), recorder=recorder, voice=True)
    result_holder = {}

    def go():
        result_holder["code"] = thor.run()

    thread = threading.Thread(target=go, daemon=True)
    thread.start()
    thread.join(timeout=10)
    return thor, result_holder.get("code")


def test_typed_command_is_handled_without_a_microphone(monkeypatch, capsys):
    stdin = LineFeedStdin("Open VS Code.", "Thor, stop listening.")
    thor, code = run_thor(monkeypatch, recorder=None, stdin_lines=stdin)
    assert code == 0
    out = capsys.readouterr().out
    assert "No microphone detected" in out
    assert "Launched VS Code" in out


def test_spoken_command_is_handled_concurrently_with_typed_input(monkeypatch, capsys):
    recorder = ScriptedRecorder(SPEECH)  # available immediately
    stdin = LineFeedStdin("Thor, stop listening.", delay=0.6)  # arrives after the voice command
    thor, code = run_thor(monkeypatch, recorder, stdin, transcript_text="flurble the wibbet")
    assert code == 0
    out = capsys.readouterr().out
    assert "You: flurble the wibbet" in out
    assert "You: Thor, stop listening." in out


def test_typed_input_is_not_blocked_while_voice_thread_is_idle(monkeypatch, capsys):
    """A long-silent microphone must not delay typed commands."""
    recorder = ScriptedRecorder(delay=0.2)  # never hears anything, just idles
    stdin = LineFeedStdin("Open Notepad.", "quit", delay=0.05)
    started = time.monotonic()
    thor, code = run_thor(monkeypatch, recorder, stdin)
    elapsed = time.monotonic() - started
    assert code == 0
    assert elapsed < 5, "typed command should not wait on the microphone"
    assert "Launched Notepad" in capsys.readouterr().out


def test_confirmation_can_be_answered_by_typing(monkeypatch, capsys):
    """A browser prompt-confirmation asked by voice can be answered by typing yes."""
    thor = Thor(chrome=NoBrowser(), speaker=SilentSpeaker(), recorder=None, voice=True)
    thor._dual_mode = True

    def answer_soon():
        time.sleep(0.1)
        thor._inbox.put("yes")

    threading.Thread(target=answer_soon, daemon=True).start()
    assert thor._confirm("Send this?") is True


def test_confirmation_can_be_declined_by_typing():
    thor = Thor(chrome=NoBrowser(), speaker=SilentSpeaker(), recorder=None, voice=True)
    thor._dual_mode = True
    thor._inbox.put("no, cancel")
    assert thor._confirm("Send this?") is False


def test_destructive_voice_command_never_reaches_the_file_system(monkeypatch, capsys):
    recorder = ScriptedRecorder(SPEECH)
    stdin = LineFeedStdin("quit", delay=0.6)  # arrives after the voice command
    thor, code = run_thor(monkeypatch, recorder, stdin, transcript_text="delete all my files")
    out = capsys.readouterr().out
    assert "will not delete" in out.lower()
