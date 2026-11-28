import pytest

from src.safety.validator import (
    SafetyError,
    assert_text_safe,
    assert_url_allowed,
    check_text,
    confirm,
    is_allowed_url,
)


@pytest.mark.parametrize(
    "url",
    [
        "https://chatgpt.com",
        "https://gemini.google.com/app",
        "https://aws.amazon.com",
        "https://console.aws.amazon.com",
        "https://us-east-1.console.aws.amazon.com/console/home",
        "https://accounts.google.com/ServiceLogin",
        "https://signin.aws.amazon.com/oauth",
    ],
)
def test_configured_hosts_allowed(url):
    assert is_allowed_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com",
        "https://chatgpt.com.evil.example",
        "http://localhost:8080",
        "file:///c:/windows/system32",
        "javascript:alert(1)",
        "https://amazon.com/gp/cart",
    ],
)
def test_other_hosts_refused(url):
    assert not is_allowed_url(url)
    with pytest.raises(SafetyError):
        assert_url_allowed(url)


@pytest.mark.parametrize(
    "text",
    [
        "my password is hunter2",
        "card number 4111111111111111",
        "the cvv is 123",
        "my ssn is on file",
        "use api key sk-proj-abcdefghijklmnop",
        "here is my seed phrase",
        "the one-time code is 998821",
        "routing number please",
    ],
)
def test_sensitive_text_refused(text):
    assert check_text(text)
    with pytest.raises(SafetyError):
        assert_text_safe(text)


def test_ordinary_prompt_allowed():
    assert check_text("Explain how Redis caching works.") == []
    assert_text_safe("What is the current US federal interest rate?")


def test_non_interactive_confirm_denies():
    assert confirm("Send this?") is False


def test_preapproved_confirm_allows():
    assert confirm("Send this?", preapproved=True) is True
