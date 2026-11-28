"""Safety gates for browser automation: domain allowlist, sensitive-text refusal,
and the confirmation step that must pass before anything is submitted.
"""

from __future__ import annotations

import re
import sys
from urllib.parse import urlsplit

from src.browser.websites import allowed_hosts

_SENSITIVE = (
    (r"\bpass(?:word|phrase|wd)\b", "a password"),
    (r"\b(?:credit|debit)\s+card\b|\bcard\s+number\b", "card details"),
    (r"\bcvv\b|\bcvc\b|\bsecurity\s+code\b", "a card security code"),
    (r"\bssn\b|\bsocial\s+security\b", "a social security number"),
    (r"\bbank\s+account\b|\brouting\s+number\b|\bsort\s+code\b", "bank account details"),
    (r"\b(?:api|secret|private|access)\s+key\b|\bsk-[A-Za-z0-9_-]{16,}", "a secret key"),
    (r"\bseed\s+phrase\b|\bmnemonic\b|\bprivate\s+key\b", "a wallet secret"),
    (r"\b(?:otp|one[\s-]time\s+(?:code|password)|2fa|verification\s+code)\b", "a one-time code"),
    (r"\b(?:pin)\s+(?:number|code)\b", "a PIN"),
    (r"\b\d{13,19}\b", "what looks like a card or account number"),
)


class SafetyError(Exception):
    """Raised when a request is refused on safety grounds."""


def check_text(text: str) -> list[str]:
    """Return human-readable reasons the text must not be typed into a page."""
    return [label for pattern, label in _SENSITIVE if re.search(pattern, text, re.IGNORECASE)]


def assert_text_safe(text: str) -> None:
    found = check_text(text)
    if found:
        raise SafetyError(
            "Refusing to type this: it appears to contain " + ", ".join(found) + "."
        )


def is_allowed_url(url: str) -> bool:
    """True only for hosts belonging to a configured website."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return False
    host = (parts.hostname or "").lower()
    return any(host == a or host.endswith("." + a) for a in allowed_hosts())


def assert_url_allowed(url: str) -> None:
    if not is_allowed_url(url):
        raise SafetyError(f"Refusing to navigate to an unconfigured address: {url}")


def confirm(question: str, preapproved: bool = False) -> bool:
    """Ask the user to approve an irreversible page action.

    Non-interactive sessions deny rather than assume consent.
    """
    if preapproved:
        print(f"[confirm] AUTO_SEND is on, proceeding without asking: {question}")
        return True
    if not sys.stdin or not sys.stdin.isatty():
        print(f"[confirm] No interactive terminal, so not proceeding: {question}")
        return False
    answer = input(f"{question} [y/N] ").strip().lower()
    return answer in ("y", "yes")
