"""Drive Google Chrome with Playwright against a dedicated, persistent profile.

The profile lives outside the user's own Chrome data so sign-ins made once in the
assistant's window are reused, and the user's everyday browser is never touched.
No credentials are read or supplied here: logging in is always done by hand.
"""

from __future__ import annotations

import os
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.parse import urlsplit

import pyperclip
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

from src.browser.websites import Site
from src.safety.validator import assert_text_safe, assert_url_allowed

DEFAULT_PROFILE_DIR = Path.home() / ".voice-assistant" / "chrome-profile"


class BrowserError(Exception):
    pass


class LoginRequired(BrowserError):
    def __init__(self, site: Site, url: str):
        super().__init__(
            f"{site.name} is asking for sign-in. Please log in manually in the assistant's "
            f"Chrome window, then repeat the command. (landed on {url})"
        )
        self.site = site
        self.url = url


class InputNotFound(BrowserError):
    pass


class ChromeController:
    def __init__(
        self,
        profile_dir: Path | str | None = None,
        headless: bool = False,
        nav_timeout_ms: int = 45_000,
        input_timeout_ms: int = 20_000,
    ):
        self.profile_dir = Path(profile_dir or os.getenv("CHROME_PROFILE_DIR") or DEFAULT_PROFILE_DIR)
        self.headless = headless
        self.nav_timeout_ms = nav_timeout_ms
        self.input_timeout_ms = input_timeout_ms
        self._pw = None
        self._context = None
        self._active = None  # the tab the last command used

    def __enter__(self) -> "ChromeController":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    def start(self) -> None:
        if self._context is not None:
            return
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._pw = sync_playwright().start()
        try:
            self._context = self._pw.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                channel="chrome",
                headless=self.headless,
                no_viewport=not self.headless,
                args=["--start-maximized"] if not self.headless else [],
            )
        except PlaywrightError as exc:
            self._pw.stop()
            self._pw = None
            raise BrowserError(
                "Could not start Chrome with the assistant profile at "
                f"{self.profile_dir}. If an assistant window is already open, close it first. "
                f"Chrome reported: {exc}"
            ) from exc
        self._context.set_default_navigation_timeout(self.nav_timeout_ms)

    def stop(self) -> None:
        with suppress(Exception):
            if self._context is not None:
                self._context.close()
        with suppress(Exception):
            if self._pw is not None:
                self._pw.stop()
        self._context = None
        self._pw = None
        self._active = None

    @contextmanager
    def _guard(self, what: str):
        """Turn any Playwright failure into an error Thor reports instead of crashing."""
        try:
            yield
        except PlaywrightError as exc:
            raise BrowserError(
                f"I could not {what}. If you closed Thor's Chrome window, restart Thor. "
                f"({str(exc).splitlines()[0]})"
            ) from exc

    @property
    def page(self):
        if self._context is None:
            raise BrowserError("Chrome is not running. Call start() first.")
        if self._active is not None and not self._active.is_closed():
            return self._active
        pages = [p for p in self._context.pages if not p.is_closed()]
        return pages[0] if pages else self._context.new_page()

    def open_blank(self):
        page = self.page
        if page.url in ("", "about:blank", "chrome://newtab/"):
            return page
        return self._context.new_page()

    def navigate(self, site: Site):
        assert_url_allowed(site.url)
        with self._guard(f"open {site.name}"):
            page = self.page
            page.goto(site.url, wait_until="domcontentloaded")
            self._settle(page)
        self._active = page
        if self._at_login_wall(site, page.url):
            raise LoginRequired(site, page.url)
        return page

    def ensure_open(self, site: Site):
        """Reuse a tab already on the site; otherwise navigate to it."""
        host = urlsplit(site.url).hostname
        with self._guard(f"switch to {site.name}"):
            for page in self._context.pages if self._context else []:
                if not page.is_closed() and urlsplit(page.url).hostname == host:
                    if not self._at_login_wall(site, page.url):
                        page.bring_to_front()
                        self._active = page
                        return page
        return self.navigate(site)

    def fill_prompt(self, site: Site, text: str) -> str:
        """Put text into the site's main input. Never submits. Returns what landed."""
        assert_text_safe(text)
        if not site.supports_prompt:
            raise InputNotFound(
                f"{site.name} has no chat or prompt box configured, so I can only open it."
            )
        with self._guard(f"type into {site.name}"):
            return self._fill(site, text)

    def _fill(self, site: Site, text: str) -> str:
        page = self.page
        try:
            box = self._find(page, site.input_selectors, "input")
        except InputNotFound as exc:
            raise InputNotFound(
                f"I could not find the message box on {site.name}, so nothing was typed. "
                "The page may be asking you to log in or pass a check in Thor's Chrome window."
            ) from exc
        box.click()
        page.keyboard.press("ControlOrMeta+a")
        page.keyboard.press("Delete")
        page.keyboard.insert_text(text)
        landed = self._read_back(box)
        if not self._contains(landed, text):
            pyperclip.copy(text)
            box.click()
            page.keyboard.press("ControlOrMeta+a")
            page.keyboard.press("ControlOrMeta+v")
            landed = self._read_back(box)
        if not self._contains(landed, text):
            raise InputNotFound(
                f"Typed into {site.name} but the box still reads {landed!r}; not submitting."
            )
        return landed

    def send(self, site: Site) -> None:
        """Submit what is already in the input. Only call after explicit approval."""
        with self._guard(f"send the message on {site.name}"):
            page = self.page
            box = self._find(page, site.input_selectors, "input")
            before = self._read_back(box).strip()
            try:
                self._find(page, site.send_selectors, "send button").click()
            except InputNotFound:
                box.click()
                page.keyboard.press("Enter")
            # Sent means the text left the box; a click alone proves nothing.
            for _ in range(20):
                if not before or not self._contains(self._read_back(box), before):
                    break
                page.wait_for_timeout(250)
            else:
                raise BrowserError(
                    f"I pressed send, but the text is still in the {site.name} box. Please check it."
                )
            self._settle(page)

    @staticmethod
    def _contains(landed: str, text: str) -> bool:
        return " ".join(text.split()) in " ".join(landed.split())

    def _find(self, page, selectors: tuple[str, ...], what: str):
        """Wait for any candidate to appear, then return the most preferred one."""
        with suppress(PlaywrightTimeout, PlaywrightError):
            page.wait_for_selector(", ".join(selectors), state="visible", timeout=self.input_timeout_ms)
        for selector in selectors:
            locator = page.locator(f"{selector}:visible").first
            with suppress(PlaywrightTimeout, PlaywrightError):
                locator.wait_for(state="visible", timeout=750)
                if locator.is_enabled():
                    return locator
        raise InputNotFound(f"Could not find the {what} on {page.url}")

    @staticmethod
    def _read_back(locator) -> str:
        with suppress(PlaywrightError):
            value = locator.input_value()
            if value:
                return value
        with suppress(PlaywrightError):
            return locator.inner_text()
        return ""

    @staticmethod
    def _settle(page) -> None:
        with suppress(PlaywrightTimeout, PlaywrightError):
            page.wait_for_load_state("networkidle", timeout=8_000)

    @staticmethod
    def _at_login_wall(site: Site, url: str) -> bool:
        return any(pattern.lower() in url.lower() for pattern in site.login_url_patterns)
