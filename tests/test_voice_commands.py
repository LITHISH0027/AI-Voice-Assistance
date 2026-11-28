"""Opening a website and asking something in one utterance."""

from __future__ import annotations

import pytest

from src.commands.parser import Action, parse
from src.commands.router import Intent, route


@pytest.mark.parametrize(
    "spoken, site, prompt",
    [
        ("Open ChatGPT and explain Redis.", "chatgpt", "Explain Redis."),
        ("Open ChatGPT and explain what Redis is.", "chatgpt", "Explain what Redis is."),
        ("ChatGPT, explain Redis.", "chatgpt", "Explain Redis."),
        # punctuation and articles Whisper adds, which used to drop the prompt
        ("Open ChatGPT and explain what is Redis.", "chatgpt", "Explain what is Redis."),
        ("Open ChatGPT and, explain what is Redis.", "chatgpt", "Explain what is Redis."),
        ("Open the ChatGPT and explain what is Redis.", "chatgpt", "Explain what is Redis."),
        ("Open chat GPT to explain what is Redis.", "chatgpt", "Explain what is Redis."),
        ("Open ChatGPT. And explain Redis.", "chatgpt", "Explain Redis."),
    ],
)
def test_instruction_after_opening_is_typed_and_never_offered_for_sending(spoken, site, prompt):
    command = route(spoken).browser
    assert (command.action, command.site.key, command.prompt) == (Action.TYPE_PROMPT, site, prompt)
    assert command.submit is False and command.ignored == ""


@pytest.mark.parametrize(
    "spoken",
    [
        "Open Gemini and ask what Redis is.",
        "Open Gemini and ask what Redis is to Gemini.",
        "Open Gemini and ask what is Redis, to Gemini.",
        "Open Gemini and ask what is Redis in Gemini?",
        "Ask what Redis is to Gemini.",
    ],
)
def test_ask_types_the_clean_question(spoken):
    command = route(spoken).browser
    assert command.site.key == "gemini"
    assert command.prompt == "What is Redis?"
    # "ask" means Thor offers to send, which still needs an explicit yes.
    assert command.submit is True


@pytest.mark.parametrize(
    "spoken, prompt",
    [
        ("Open Gemini and ask how ChatGPT compares to Gemini.", "How ChatGPT compares to Gemini?"),
        ("Open Gemini and ask what is similar to Gemini.", "What is similar to Gemini?"),
        ("Open Gemini and ask how to log in to Gemini.", "How to log in to Gemini?"),
        ("Open ChatGPT and explain how to connect to ChatGPT.", "Explain how to connect to ChatGPT."),
    ],
)
def test_a_destination_that_belongs_to_the_question_is_kept(spoken, prompt):
    assert route(spoken).browser.prompt == prompt


@pytest.mark.parametrize(
    "spoken, prompt",
    [
        ("Open Gemini and ask what the capital of France is.", "What is the capital of France?"),
        ("Open Gemini and ask what kind of database Redis is.", "What kind of database Redis is?"),
        ("Open Gemini and ask what time it is.", "What time it is?"),
        ("Open ChatGPT and tell me what Redis is.", "What is Redis?"),
    ],
)
def test_word_order_changes_only_when_it_is_safe(spoken, prompt):
    assert route(spoken).browser.prompt == prompt


def test_dictated_text_is_left_exactly_as_said():
    command = route("Enter this prompt in Gemini: what Redis is to Gemini").browser
    assert command.prompt == "what Redis is to Gemini" and not command.submit


def test_tidying_can_be_turned_off():
    assert parse("Open Gemini and ask what Redis is", refine_prompts=False).prompt == "what Redis is"


def test_opening_alone_types_nothing():
    command = route("Open ChatGPT.").browser
    assert command.action is Action.NAVIGATE and command.prompt == "" and not command.submit


@pytest.mark.parametrize("spoken", ["Explain Redis.", "Explain what Redis is.", "What is Redis?"])
def test_a_standalone_question_goes_to_thor(spoken):
    decision = route(spoken)
    assert decision.intent is Intent.QUESTION and decision.browser is None


@pytest.mark.parametrize("spoken", ["Enter the prompt in Gemini.", "Open Gemini and ask.", "Open Gemini and type:"])
def test_missing_text_asks_for_it(spoken):
    decision = route(spoken)
    assert decision.intent is Intent.CLARIFY and decision.browser is None
    assert "no text followed" in decision.reason
