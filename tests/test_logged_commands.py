"""Commands from the live microphone log, and the tool that compares speech models."""

from __future__ import annotations

import pytest

from src.assistant import Thor
from src.commands.router import Intent, route
from src.speech.tts import SilentSpeaker
from tools.stt_compare import PHRASES, action_of, compare, verdict, word_errors


@pytest.mark.parametrize("phrase, wanted", PHRASES.items())
def test_correctly_heard_commands_are_routed_correctly(phrase, wanted):
    assert action_of(phrase) == wanted


@pytest.mark.parametrize("spoken", ["Open ChatGPT explain Redis.", "ChatGPT, explain Redis."])
def test_an_instruction_without_ask_or_type_is_typed_not_sent(spoken):
    command = route(spoken).browser
    assert command.prompt == "Explain Redis." and not command.submit


@pytest.mark.parametrize("spoken", ["Contactivity, expand Redis.", "Mobile, ChatGPT, explain the list."])
def test_garbled_transcripts_do_nothing_in_the_browser(spoken):
    assert route(spoken).browser is None


class Chrome:
    def __init__(self):
        self.calls = []

    def start(self):
        pass

    def navigate(self, site):
        self.calls.append(f"open {site.key}")


def test_words_nothing_acts_on_are_reported_not_silently_dropped(capsys):
    chrome = Chrome()
    Thor(chrome=chrome, speaker=SilentSpeaker()).handle("Open ChatGPT X-Paint Redis.")
    assert chrome.calls == ["open chatgpt"]
    out = capsys.readouterr().out
    assert "did not understand 'X-Paint Redis'" in out and "typed nothing" in out


@pytest.mark.parametrize(
    "spoken",
    ["Open ChatGPT.", "Open ChatGPT please.", "Open the AWS console for me.", "open chrome and go to gemini",
     "Open the AWS website.", "Open the Gemini website now, thank you."],
)
def test_polite_filler_is_not_reported_as_ignored(spoken):
    decision = route(spoken)
    assert decision.intent is Intent.BROWSER and decision.browser.ignored == ""


def test_transcription_errors_are_told_apart_from_router_errors():
    said, wanted = "Open ChatGPT and ask it to explain Redis.", PHRASES["Open ChatGPT and ask it to explain Redis."]
    assert verdict(said, wanted, "open chat GPT and ask it to explain Redis") == "correct action"
    assert verdict(said, wanted, "Mobile, ChatGPT, explain the list.") == "TRANSCRIPTION error"
    assert verdict("Open ChatGPT.", "question", "Open ChatGPT.") == "ROUTER error"


def test_word_errors_are_counted():
    assert word_errors("explain Redis caching", "Explain Redis, caching.") == 0
    assert word_errors("explain Redis caching", "expand the list") == 3


def test_compare_without_recordings_says_how_to_make_them(tmp_path, capsys):
    assert compare(tmp_path) == 1
    assert "record" in capsys.readouterr().out
