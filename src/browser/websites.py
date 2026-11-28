"""Explicit website registry for voice-driven browser navigation.

URLs are never guessed from spoken text: a command only reaches the browser if it
resolves to an entry here (or in config/websites.json, which overrides by key).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "websites.json"

CHROME_WORDS = frozenset(
    {"chrome", "google chrome", "the browser", "browser", "a browser", "new tab", "a new tab"}
)


@dataclass(frozen=True)
class Site:
    key: str
    name: str
    url: str
    aliases: tuple[str, ...] = ()
    input_selectors: tuple[str, ...] = ()
    send_selectors: tuple[str, ...] = ()
    login_url_patterns: tuple[str, ...] = ()
    hosts: tuple[str, ...] = ()

    @property
    def supports_prompt(self) -> bool:
        return bool(self.input_selectors)

    @property
    def allowed_hosts(self) -> tuple[str, ...]:
        host = urlsplit(self.url).hostname or ""
        return tuple(h for h in (host, *self.hosts) if h)


_BUILTIN: tuple[Site, ...] = (
    Site(
        key="chatgpt",
        name="ChatGPT",
        url="https://chatgpt.com",
        aliases=("chatgpt", "chat gpt", "chat g p t", "gpt", "openai", "open ai"),
        input_selectors=(
            "#prompt-textarea",
            "#mobile-composer-prompt",
            "textarea[aria-label*='ChatGPT' i]",
            "textarea[placeholder*='Ask' i]",
            "form div[contenteditable='true']",
            "form textarea",
            "div.ProseMirror[contenteditable='true']",
            "main [role='textbox'][contenteditable='true']",
            "main textarea:not([readonly])",
        ),
        send_selectors=(
            "button[data-testid='send-button']",
            "button[aria-label='Send message']",
            "button[aria-label*='Send' i]",
        ),
        login_url_patterns=("auth.openai.com", "/auth/login", "chatgpt.com/auth"),
        hosts=("openai.com", "auth.openai.com", "oaistatic.com"),
    ),
    Site(
        key="gemini",
        name="Gemini",
        url="https://gemini.google.com/app",
        aliases=("gemini", "google gemini", "gemini ai", "bard"),
        input_selectors=(
            "div.ql-editor[contenteditable='true']",
            "rich-textarea div[contenteditable='true']",
            "div[role='textbox'][contenteditable='true']",
        ),
        send_selectors=(
            "button.send-button",
            "button[aria-label*='Send' i]",
            "button[mattooltip*='Send' i]",
        ),
        login_url_patterns=("accounts.google.com", "ServiceLogin", "/signin"),
        hosts=("gemini.google.com", "accounts.google.com", "google.com"),
    ),
    Site(
        key="claude",
        name="Claude",
        url="https://claude.ai",
        aliases=("claude", "claude ai", "anthropic"),
        input_selectors=(
            "div[contenteditable='true'].ProseMirror",
            "fieldset div[contenteditable='true']",
            "div[contenteditable='true'][role='textbox']",
        ),
        send_selectors=(
            "button[aria-label*='Send' i]",
            "button[data-testid='send-button']",
        ),
        login_url_patterns=("claude.ai/login", "/login", "/magic-link"),
        hosts=("claude.ai", "anthropic.com"),
    ),
    Site(
        key="aws",
        name="AWS homepage",
        url="https://aws.amazon.com",
        aliases=(
            "aws",
            "aws website",
            "aws home",
            "aws homepage",
            "amazon aws",
            "amazon web services",
            "amazon web services website",
        ),
        hosts=("aws.amazon.com", "amazonaws.com"),
    ),
    Site(
        key="aws_console",
        name="AWS Console",
        url="https://console.aws.amazon.com",
        aliases=(
            "aws",
            "aws console",
            "amazon aws console",
            "aws management console",
            "amazon web services",
            "amazon web services console",
            "the console",
        ),
        login_url_patterns=("signin.aws.amazon.com", "/signin", "oauth"),
        hosts=("console.aws.amazon.com", "aws.amazon.com", "signin.aws.amazon.com", "amazonaws.com"),
    ),
)


def _merge_overrides(sites: tuple[Site, ...]) -> tuple[Site, ...]:
    if not CONFIG_PATH.exists():
        return sites
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    by_key = {s.key: s for s in sites}
    for key, patch in raw.items():
        fields = {k: tuple(v) if isinstance(v, list) else v for k, v in patch.items()}
        base = by_key.get(key)
        by_key[key] = replace(base, **fields) if base else Site(key=key, **fields)
    return tuple(by_key.values())


SITES: tuple[Site, ...] = _merge_overrides(_BUILTIN)
SITES_BY_KEY = {s.key: s for s in SITES}


def allowed_hosts() -> frozenset[str]:
    return frozenset(h for s in SITES for h in s.allowed_hosts)


def is_chrome_only(phrase: str) -> bool:
    return _normalize(phrase) in CHROME_WORDS


def resolve(phrase: str) -> tuple[Site, ...]:
    """Match a spoken site phrase. Returns one site, several (ambiguous), or none."""
    return find_site(phrase)[0]


def find_site(phrase: str) -> tuple[tuple[Site, ...], int, int]:
    """Locate the longest site alias in `phrase`, with its span in the original string.

    Several sites come back when they share the winning alias, e.g. a bare "AWS"
    could be the homepage or the console.
    """
    # Punctuation becomes spaces one-for-one so the returned span still indexes `phrase`.
    text = re.sub(r"[^a-z0-9]", " ", phrase.lower())
    best_len, span, matched = 0, (0, 0), []
    for site in SITES:
        for alias in site.aliases:
            if len(alias) < best_len:
                continue
            found = re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text)
            if not found:
                continue
            if len(alias) > best_len:
                best_len, span, matched = len(alias), found.span(), []
            if site not in matched:
                matched.append(site)
    return tuple(matched), span[0], span[1]


def _normalize(phrase: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", phrase.lower())
    text = re.sub(r"\b(the|a|an|please|google)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()
