"""Putting a dictated prompt into ChatGPT: extraction, submitting, and failures."""

from __future__ import annotations

import pytest
from playwright.sync_api import Error as PlaywrightError

from src.assistant import Thor
from src.browser.chrome_controller import BrowserError, ChromeController, InputNotFound
from src.browser.websites import SITES_BY_KEY
from src.commands.parser import Action
from src.commands.router import Intent, route
from src.speech.tts import SilentSpeaker

CHATGPT = SITES_BY_KEY["chatgpt"]


@pytest.mark.parametrize(
    "spoken, prompt, submit",
    [
        ("Open ChatGPT and ask it to explain Redis.", "Explain Redis.", True),
        ("Enter this prompt in ChatGPT: explain Redis caching.", "explain Redis caching", False),
        ("Send this to ChatGPT: write a Python program to sort a list.", "write a Python program to sort a list", True),
        ("Can you enter the prompt in ChatGPT explain Redis", "explain Redis", False),
        ("Open Chat GPT. Enter this prompt, explain Redis caching.", "explain Redis caching", False),
        ("Type explain Redis into ChatGPT", "explain Redis", False),
        ("Ask ChatGPT to explain Redis", "Explain Redis.", True),
        ("In ChatGPT, type hello and send it", "hello", True),
        ("Open ChatGPT and write a poem about rain", "write a poem about rain", False),
        ("Thor, can you ask ChatGPT to compare Gemini and Claude?", "Compare Gemini and Claude?", True),
    ],
)
def test_prompt_is_extracted_whole(spoken, prompt, submit):
    decision = route(spoken)
    assert decision.intent is Intent.BROWSER, decision.reason
    command = decision.browser
    assert command.action is Action.TYPE_PROMPT and command.site.key == "chatgpt"
    assert command.prompt == prompt
    assert command.submit is submit


def test_a_spoken_question_for_chatgpt_is_not_answered_locally():
    command = route("Can you ask ChatGPT what is Redis?").browser
    assert command.prompt.startswith("What is Redis?") and command.submit


@pytest.mark.parametrize(
    "spoken",
    ["Can you enter the problem, ChatGPT?", "Enter this prompt in ChatGPT", "Send this to ChatGPT."],
)
def test_a_request_without_text_asks_for_it_and_skips_the_model(spoken):
    decision = route(spoken)
    assert decision.intent is Intent.CLARIFY and decision.settled
    assert "no text followed" in decision.reason


@pytest.mark.parametrize("spoken", ["What is ChatGPT?", "tell me about ChatGPT", "write an essay on Claude"])
def test_talk_about_a_site_is_not_a_prompt_for_it(spoken):
    decision = route(spoken)
    assert decision.browser is None


# ---------------------------------------------------------------- Thor's side


class FakeChrome:
    def __init__(self, fail=None):
        self.fail = fail
        self.calls = []

    def start(self):
        self.calls.append("start")

    def ensure_open(self, site):
        self.calls.append(f"open {site.key}")

    def fill_prompt(self, site, text):
        if self.fail == "fill":
            raise InputNotFound("I could not find the message box on ChatGPT, so nothing was typed.")
        self.calls.append(f"fill {text}")
        return text

    def send(self, site):
        if self.fail == "send":
            raise BrowserError("I pressed send, but the text is still in the ChatGPT box.")
        self.calls.append("send")


def run(spoken, chrome, monkeypatch, approve=True):
    monkeypatch.setattr("src.assistant.confirm", lambda *a, **k: approve)
    thor = Thor(chrome=chrome, speaker=SilentSpeaker())
    assert thor.handle(spoken) is True


def test_ask_opens_types_and_sends_after_a_yes(monkeypatch, capsys):
    chrome = FakeChrome()
    run("Ask ChatGPT to explain Redis", chrome, monkeypatch)
    assert chrome.calls == ["start", "open chatgpt", "fill Explain Redis.", "send"]
    assert "Sent." in capsys.readouterr().out


def test_ask_without_a_yes_is_not_sent(monkeypatch):
    chrome = FakeChrome()
    run("Ask ChatGPT to explain Redis", chrome, monkeypatch, approve=False)
    assert "send" not in chrome.calls


def test_enter_only_types_even_with_auto_send(monkeypatch, capsys):
    monkeypatch.setenv("AUTO_SEND", "true")
    chrome = FakeChrome()
    run("Enter this prompt in ChatGPT: explain Redis caching", chrome, monkeypatch)
    assert chrome.calls[-1] == "fill explain Redis caching"
    assert "did not send it" in capsys.readouterr().out


@pytest.mark.parametrize("step, message", [("fill", "nothing was typed"), ("send", "still in the ChatGPT box")])
def test_browser_failures_are_reported_and_success_is_not_claimed(monkeypatch, capsys, step, message):
    run("Ask ChatGPT to explain Redis", FakeChrome(fail=step), monkeypatch)
    out = capsys.readouterr().out
    assert message in out
    assert "Sent." not in out
    if step == "fill":
        assert "Verified" not in out


# --------------------------------------------------------- controller's side


class FakeBox:
    def __init__(self, accepts=True):
        self.text, self.accepts = "", accepts

    def click(self):
        pass

    def input_value(self):
        return self.text

    def inner_text(self):
        return self.text


class FakePage:
    url = "https://chatgpt.com/"

    def __init__(self, box, clears_on_send=True, error=None):
        self.box, self.clears_on_send, self.error = box, clears_on_send, error
        self.keyboard = self

    def insert_text(self, text):
        if self.error:
            raise self.error
        if self.box.accepts:
            self.box.text = text

    def press(self, key):
        if key == "Enter" and self.clears_on_send:
            self.box.text = ""

    def wait_for_timeout(self, ms):
        pass

    def wait_for_load_state(self, *a, **k):
        pass

    def is_closed(self):
        return False


def controller(page, find=None):
    chrome = ChromeController()
    chrome._active = page
    chrome._context = type("Context", (), {"pages": [page]})()

    def default_find(_page, _selectors, what):
        if what == "send button":
            raise InputNotFound("no button")
        return page.box

    chrome._find = find or default_find
    return chrome


@pytest.fixture(autouse=True)
def no_clipboard(monkeypatch):
    monkeypatch.setattr("src.browser.chrome_controller.pyperclip.copy", lambda text: None)


def test_text_is_verified_in_the_box():
    page = FakePage(FakeBox())
    assert controller(page).fill_prompt(CHATGPT, "explain Redis") == "explain Redis"


def test_text_that_does_not_arrive_is_a_failure():
    with pytest.raises(InputNotFound, match="not submitting"):
        controller(FakePage(FakeBox(accepts=False))).fill_prompt(CHATGPT, "explain Redis")


def test_missing_input_says_nothing_was_typed():
    def nothing(page, selectors, what):
        raise InputNotFound("none")

    with pytest.raises(InputNotFound, match="nothing was typed"):
        controller(FakePage(FakeBox()), find=nothing).fill_prompt(CHATGPT, "explain Redis")


def test_a_playwright_error_becomes_a_reported_error():
    page = FakePage(FakeBox(), error=PlaywrightError("Target page has been closed"))
    with pytest.raises(BrowserError, match="could not type into ChatGPT"):
        controller(page).fill_prompt(CHATGPT, "explain Redis")


def test_send_is_confirmed_by_the_box_emptying():
    page = FakePage(FakeBox())
    chrome = controller(page)
    chrome.fill_prompt(CHATGPT, "explain Redis")
    chrome.send(CHATGPT)
    assert page.box.text == ""


def test_send_that_leaves_the_text_behind_is_a_failure():
    page = FakePage(FakeBox(), clears_on_send=False)
    chrome = controller(page)
    chrome.fill_prompt(CHATGPT, "explain Redis")
    with pytest.raises(BrowserError, match="still in the ChatGPT box"):
        chrome.send(CHATGPT)


def test_an_open_chatgpt_tab_is_reused():
    class Tab(FakePage):
        fronted = False

        def bring_to_front(self):
            self.fronted = True

    tab = Tab(FakeBox())
    chrome = controller(tab)
    chrome.navigate = lambda site: pytest.fail("should not reload an open ChatGPT tab")
    assert chrome.ensure_open(CHATGPT) is tab and tab.fronted
