"""Live browser checks. These drive a real Chrome window against the real sites.

Opt in with LIVE_BROWSER_TESTS=1, since they need network access and are slow:

    LIVE_BROWSER_TESTS=1 python -m pytest tests/test_browser_live.py -v -s

Nothing here submits a prompt: the send path is only reached after a human
confirmation, and these tests assert the text is left sitting in the box.
"""

from __future__ import annotations

import os

import pytest

from src.browser.chrome_controller import ChromeController, LoginRequired
from src.browser.websites import SITES_BY_KEY
from src.commands.parser import Action, parse
from src.main import handle

pytestmark = pytest.mark.skipif(
    os.getenv("LIVE_BROWSER_TESTS", "").strip().lower() not in ("1", "true", "yes"),
    reason="set LIVE_BROWSER_TESTS=1 to run the live browser checks",
)


@pytest.fixture(scope="module")
def chrome():
    controller = ChromeController()
    controller.start()
    yield controller
    controller.stop()


def test_1_open_chrome(chrome):
    page = chrome.open_blank()
    assert page is not None


@pytest.mark.parametrize(
    "key, expect_host",
    [
        ("chatgpt", "chatgpt.com"),
        ("gemini", "gemini.google.com"),
        ("aws", "aws.amazon.com"),
    ],
)
def test_2_to_4_navigate(chrome, key, expect_host):
    page = chrome.navigate(SITES_BY_KEY[key])
    assert expect_host in page.url


def test_5_and_8_aws_console_or_login_wall(chrome):
    """The console needs a login, so either it opens or we report it clearly."""
    site = SITES_BY_KEY["aws_console"]
    try:
        page = chrome.navigate(site)
    except LoginRequired as exc:
        assert "log in manually" in str(exc)
        return
    assert "console.aws.amazon.com" in page.url


@pytest.mark.parametrize(
    "key, prompt",
    [
        ("gemini", "What is the current US federal interest rate?"),
        ("chatgpt", "Explain how Redis caching works."),
    ],
)
def test_6_and_7_enter_prompt_without_sending(chrome, key, prompt):
    site = SITES_BY_KEY[key]
    chrome.navigate(site)
    landed = chrome.fill_prompt(site, prompt)
    assert prompt in landed


def test_9_ambiguous_command_does_not_navigate(chrome, capsys):
    before = chrome.page.url
    handle("Open AWS.", chrome)
    assert "Did you mean" in capsys.readouterr().out
    assert chrome.page.url == before


def test_end_to_end_spoken_command_is_left_unsent(chrome, capsys):
    spoken = "Go to Gemini and ask what is the current US federal interest rate."
    assert parse(spoken).action is Action.TYPE_PROMPT
    handle(spoken, chrome)
    out = capsys.readouterr().out
    assert "Opened Gemini" in out
    assert "not sent" in out
    assert "Left unsent" in out


def test_sensitive_prompt_is_refused_before_typing(chrome):
    from src.safety.validator import SafetyError

    site = SITES_BY_KEY["gemini"]
    chrome.navigate(site)
    with pytest.raises(SafetyError):
        chrome.fill_prompt(site, "my password is hunter2, log me in")
