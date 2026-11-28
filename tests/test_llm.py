"""Local model integration, with every Ollama reply mocked."""

from __future__ import annotations

import io
import json
import urllib.error

import numpy as np
import pytest

from src.assistant import Thor
from src.commands.answering import AnswerError, answer
from src.commands.router import Intent, route
from src.llm import client
from src.llm.interpreter import validate
from src.speech.stt import Transcript

UNAVAILABLE = client.UNAVAILABLE_MESSAGE


class FakeOllama:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append((request.full_url, json.loads(request.data), timeout))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, bytes):
            return reply
        return json.dumps({"message": {"role": "assistant", "content": reply}}).encode()


def intent(action, target=""):
    return json.dumps({"action": action, "target": target})


class RecordingSpeaker:
    speaking = False

    def __init__(self):
        self.spoken = []

    def say(self, text):
        self.spoken.append(text)

    def interrupt(self):
        pass

    def wait_until_idle(self, timeout=None):
        return True


class NoBrowser:
    def __getattr__(self, name):
        raise AssertionError(f"the browser should not be reached (called {name})")


@pytest.fixture
def ollama(monkeypatch):
    def install(*replies):
        fake = FakeOllama(*replies)
        monkeypatch.setattr("src.llm.client._open", fake)
        return fake

    for name in ("OLLAMA_URL", "OLLAMA_MODEL", "OLLAMA_NUM_CTX", "OLLAMA_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    return install


@pytest.fixture
def launched(monkeypatch):
    opened = []
    monkeypatch.setattr("src.assistant.launch", lambda app: opened.append(app.key) or app.name)
    return opened


def make_thor(**kwargs):
    speaker = RecordingSpeaker()
    return Thor(chrome=NoBrowser(), speaker=speaker, **kwargs), speaker


# ------------------------------------------------------------------ client


def test_success_sends_the_configured_local_request(ollama):
    fake = ollama("Redis is an in-memory data store.")
    assert answer("Explain what Redis is") == "Redis is an in-memory data store."
    url, body, timeout = fake.requests[0]
    assert url == "http://localhost:11434/api/chat"
    assert body["model"] == "qwen2.5:3b"
    assert body["options"]["num_ctx"] == 2048
    assert body["stream"] is False
    assert timeout == 120


def test_model_and_endpoint_are_configurable(ollama, monkeypatch):
    fake = ollama("ok")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:1.5b")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9999/")
    answer("What is Redis?")
    assert fake.requests[0][0] == "http://127.0.0.1:9999/api/chat"
    assert fake.requests[0][1]["model"] == "qwen2.5:1.5b"


@pytest.mark.parametrize(
    "name, value",
    [("OLLAMA_URL", "http://example.com:11434"), ("OLLAMA_MODEL", "glm-5.1:cloud")],
)
def test_remote_endpoints_and_cloud_models_are_refused(ollama, monkeypatch, name, value):
    fake = ollama("should never be asked")
    monkeypatch.setenv(name, value)
    with pytest.raises(AnswerError, match="unavailable"):
        answer("What is Redis?")
    assert not fake.requests


@pytest.mark.parametrize(
    "failure, detail",
    [
        (ConnectionRefusedError(), "Is Ollama running"),
        (urllib.error.HTTPError("u", 404, "not found", {}, io.BytesIO()), "not installed"),
        (TimeoutError(), "too long"),
        (urllib.error.URLError(TimeoutError()), "too long"),
    ],
)
def test_unavailable_model_and_timeouts_are_explained(ollama, failure, detail):
    ollama(failure)
    thor, speaker = make_thor()
    assert thor.handle("What is Redis?") is True
    assert UNAVAILABLE in speaker.spoken[-1] and detail in speaker.spoken[-1]


@pytest.mark.parametrize("raw", [b"not json", b"{}", b'{"message": {"content": ""}}'])
def test_invalid_server_reply_does_not_crash(ollama, raw):
    ollama(raw)
    thor, speaker = make_thor()
    assert thor.handle("What is Redis?") is True
    assert "local AI model" in speaker.spoken[-1]


# -------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "reply",
    [
        "sure, I will do that",
        "[]",
        intent("run_command", "del /s C:\\Lithish"),
        intent("delete_folder", "reports"),
        intent("open_app", "cmd.exe /c del"),
        intent("open_website", "https://evil.example"),
        intent("open_folder", "..\\..\\Windows"),
        intent("open_folder", "C:/Windows"),
    ],
)
def test_unsafe_or_malformed_model_output_is_rejected(reply):
    with pytest.raises(client.LLMInvalidResponse):
        validate(reply)


@pytest.mark.parametrize("reply", [intent("run_command", "calc"), intent("open_app", "rm -rf")])
def test_a_rejected_proposal_executes_nothing(ollama, launched, reply):
    ollama(reply)
    thor, speaker = make_thor()
    assert thor.handle("flurble the wibbet") is True
    assert launched == []
    assert "did not understand" in speaker.spoken[-1]


# ----------------------------------------------------------------- routing


@pytest.mark.parametrize("command", ["Open VS Code.", "Open Notepad."])
def test_fixed_commands_never_reach_the_model(ollama, launched, command):
    fake = ollama()
    thor, _ = make_thor()
    thor.handle(command)
    assert launched and not fake.requests


def test_destructive_requests_never_reach_the_model(ollama):
    fake = ollama()
    thor, speaker = make_thor()
    for text in ("delete my project folder", "Can you delete my project folder?"):
        thor.handle(text)
        assert "will not delete" in speaker.spoken[-1]
    assert not fake.requests


@pytest.mark.parametrize("spoken", ["get rid of my project folder", "throw away those files"])
def test_loosely_worded_deletion_is_blocked_before_the_model(spoken):
    assert route(spoken).blocked


def test_generic_folder_wording_means_the_main_folder():
    assert validate(intent("open_folder", "my project folder")).target == ""
    assert validate(intent("open_folder", "the reports folder")).target == "reports"


def test_asking_how_to_delete_is_still_a_question():
    assert route("Can you explain how to delete a file in Python?").intent is Intent.QUESTION


def test_general_question_goes_to_the_model_and_to_speech(ollama):
    ollama("**Redis** is a fast `key value` store.")
    thor, speaker = make_thor()
    thor.handle("Explain what Redis is")
    assert speaker.spoken == ["Redis is a fast key value store."]


def test_weather_is_answered_honestly_without_the_model(ollama):
    fake = ollama()
    thor, speaker = make_thor()
    thor.handle("What is the weather?")
    assert "do not have a weather tool" in speaker.spoken[-1]
    assert not fake.requests


def test_text_with_a_secret_is_not_sent_to_the_model(ollama):
    fake = ollama()
    thor, speaker = make_thor()
    thor.handle("remember my password is hunter2")
    assert not fake.requests and "will not process" in speaker.spoken[-1]


def test_free_form_request_with_answer_intent_is_answered(ollama):
    fake = ollama(intent("answer"), "Try a vegetable curry.")
    thor, speaker = make_thor()
    thor.handle("give me a dinner idea")
    assert speaker.spoken[-1] == "Try a vegetable curry."
    assert "format" in fake.requests[0][1] and "format" not in fake.requests[1][1]


@pytest.mark.parametrize("reply, expected", [("yes", ["vscode"]), ("no", [])])
def test_model_guessed_action_needs_a_spoken_or_typed_yes(ollama, launched, reply, expected):
    ollama(intent("open_app", "vscode"))
    thor, speaker = make_thor()
    thor._dual_mode = True
    original = speaker.say

    def say_and_reply(text):
        original(text)
        if text.startswith("Did you want"):
            thor._inbox.put(reply)

    speaker.say = say_and_reply
    thor.handle("I need to write some code")
    assert "Did you want me to open VS Code?" in speaker.spoken
    assert launched == expected


def test_auto_send_and_stale_input_do_not_approve_a_guess(ollama, launched, monkeypatch):
    monkeypatch.setenv("AUTO_SEND", "true")
    ollama(intent("open_app", "vscode"))
    thor, _ = make_thor()
    thor._dual_mode = True
    thor._inbox.put("yes")  # typed before the question was asked
    monkeypatch.setattr(thor._inbox, "get", _empty_after_drain(thor._inbox.get))
    thor.handle("I need to write some code")
    assert launched == []


def _empty_after_drain(real_get):
    import queue

    def get(*args, **kwargs):
        if kwargs.get("timeout"):
            raise queue.Empty
        return real_get(*args, **kwargs)

    return get


def test_unavailable_model_keeps_fixed_commands_working(ollama, launched):
    ollama(ConnectionRefusedError())
    thor, speaker = make_thor()
    assert thor.handle("flurble the wibbet") is True
    assert UNAVAILABLE in speaker.spoken[-1]
    thor.handle("Open Notepad.")
    assert launched == ["notepad"]


def test_voice_input_uses_the_same_model_path(ollama, monkeypatch):
    class Recorder:
        def listen(self, timeout_s=None):
            return np.ones(16_000, dtype=np.float32) * 0.1

    ollama("Redis is a data store.")
    monkeypatch.setattr("src.assistant.transcribe", lambda *_a, **_k: Transcript("What is Redis?"))
    thor, speaker = make_thor(recorder=Recorder(), voice=True)
    thor.handle(thor._listen_once(timeout_s=1))
    assert speaker.spoken == ["Redis is a data store."]


def test_typed_input_through_the_run_loop_reaches_the_model_and_speech(ollama, monkeypatch):
    ollama("Redis is a data store.")
    lines = iter(["Explain what Redis is", "quit"])
    def fake_input(prompt=""):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)
    thor, speaker = make_thor()
    assert thor.run() == 0
    assert "Redis is a data store." in speaker.spoken
