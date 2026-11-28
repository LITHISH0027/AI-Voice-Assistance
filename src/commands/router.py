"""Route one line of recognized speech to the subsystem that should handle it.

Spoken text never reaches a shell. Everything here classifies the words and hands
back a structured decision; the caller is what acts on it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from src.browser.websites import Site, is_chrome_only
from src.commands.parser import Action, BrowserCommand
from src.commands.parser import parse as parse_browser
from src.commands.parser import prompt_request
from src.commands.file_request import FileRequest, parse_file_request
from src.safety.file_guard import SAFETY_MESSAGE, mentions_destructive_file_action
from src.system.applications import App, find_app
from src.system.file_navigation import looks_like_folder_request

# Whisper often renders the name as Tor, Thaw, or Four.
_WAKE = re.compile(r"^\s*(?:hey\s+|ok\s+|okay\s+)?(?:thor|tor|thaw|thorr|four|for)\b[\s,.!]*", re.IGNORECASE)

_SLEEP = re.compile(
    r"^(?:"
    r"stop\s+listening|sleep|go\s+to\s+sleep|stand\s+down|that\s+is\s+all|that'?s\s+all|"
    r"quit|exit|goodbye|good\s+bye|bye|shut\s+down|power\s+down|never\s+mind\s+quit"
    r")\b",
    re.IGNORECASE,
)

_ACTION_VERB = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)*"
    r"(?:open|go\s+to|launch|start|run|navigate\s+to|visit|show\s+me|pull\s+up|bring\s+up|take\s+me\s+to)\b",
    re.IGNORECASE,
)

_INTERROGATIVE = re.compile(
    r"^(?:please\s+)?(?:what|who|why|how|when|where|which|whose|is|are|was|were|can|could|do|does|did|"
    r"should|would|will|has|have|tell\s+me|explain|define|describe|compare|summari[sz]e)\b",
    re.IGNORECASE,
)

# "Can you delete ..." is phrased as a question but is an instruction.
_POLITE_DESTRUCTIVE = re.compile(
    r"^(?:please\s+)?(?:can|could|would|will)\s+you\s+(?:please\s+)?"
    r"(?:delete|remove|erase|wipe|destroy|trash|shred|overwrite|rename|relocate|move|clean|clear|empty)\b",
    re.IGNORECASE,
)

_YES = re.compile(r"\b(?:yes|yeah|yep|yup|sure|ok|okay|confirm|send\s+it|go\s+ahead|do\s+it|please\s+do)\b", re.IGNORECASE)
_NO = re.compile(r"\b(?:no|nope|nah|cancel|stop|don'?t|do\s+not|negative|wait)\b", re.IGNORECASE)


class Intent(Enum):
    SLEEP = "sleep"
    FILE = "file"
    APP = "app"
    FOLDER = "folder"
    BROWSER = "browser"
    QUESTION = "question"
    CLARIFY = "clarify"


@dataclass(frozen=True)
class Route:
    intent: Intent
    text: str = ""
    browser: BrowserCommand | None = None
    app: App | None = None
    reason: str = ""
    sites: tuple[Site, ...] = field(default_factory=tuple)
    apps: tuple[App, ...] = field(default_factory=tuple)
    blocked: bool = False
    file: FileRequest | None = None
    settled: bool = False  # the clarification is specific; do not ask the model


def route(spoken: str, refine_prompts: bool = True) -> Route:
    raw = (spoken or "").strip()
    if not raw:
        return Route(Intent.CLARIFY, reason="I did not catch that.")

    text = _WAKE.sub("", raw, count=1).strip() or raw
    if _SLEEP.match(text):
        return Route(Intent.SLEEP, text=text)

    # "What is Gemini?" is a question about Gemini, not a request to open it.
    asking = bool(_INTERROGATIVE.match(text)) or text.rstrip().endswith("?")
    commanding = bool(_ACTION_VERB.match(text))
    # "Can you ask ChatGPT what is Redis?" is an instruction, not a question to Thor.
    prompting = prompt_request(text) is not None
    if prompting:
        asking, commanding = False, True

    # Checked before anything else, and skipped only for genuine questions
    # ("how do I delete a file in Python?"), so a destructive instruction is
    # never misread as a request to open the folder or app it names.
    if (not asking or _POLITE_DESTRUCTIVE.match(text)) and mentions_destructive_file_action(text):
        return Route(Intent.CLARIFY, text=text, reason=SAFETY_MESSAGE, blocked=True)

    if asking and not commanding:
        return Route(Intent.QUESTION, text=text)

    # A named file or a described one is handled deterministically, before the
    # app and folder registries, which do not know about files.
    wanted_file = parse_file_request(text)
    if wanted_file is not None:
        return Route(Intent.FILE, text=text, file=wanted_file)

    browser = parse_browser(text, refine_prompts=refine_prompts)
    if prompting and browser.action is Action.CLARIFY:
        return Route(Intent.CLARIFY, text=text, reason=browser.reason, settled=True)
    if browser.action is not Action.CLARIFY and _permits(text, commanding, browser):
        return Route(Intent.BROWSER, text=text, browser=browser)

    apps = find_app(text)
    if apps and (commanding or any(_is_just_name(text, a.aliases) for a in apps)):
        if len(apps) == 1:
            return Route(Intent.APP, text=text, app=apps[0])
        names = " or ".join(a.name for a in apps)
        return Route(Intent.CLARIFY, text=text, reason=f"Did you mean {names}?", apps=apps)

    if looks_like_folder_request(text) and (commanding or _FOLDER_ONLY.match(_bare(text))):
        return Route(Intent.FOLDER, text=text)

    if browser.candidates:
        return Route(Intent.CLARIFY, text=text, reason=browser.reason, sites=browser.candidates)

    if asking:
        return Route(Intent.QUESTION, text=text)
    # The browser's own wording only helps when a site was actually being asked for.
    reason = browser.reason if commanding and browser.reason else (
        "I did not understand that. You can ask me to open an app, a folder, or a website."
    )
    return Route(Intent.CLARIFY, text=text, reason=reason)


def _permits(text: str, commanding: bool, browser: BrowserCommand) -> bool:
    """Guard against an alias buried in an ordinary sentence triggering an action.

    "Open Gemini" is a command. "I hate Gemini" merely mentions it, and
    "delete all my files" must not launch Explorer by matching "my files".
    A spoken prompt verb ("ask", "type") is itself an instruction, so those pass.
    """
    if browser.action is Action.TYPE_PROMPT or commanding:
        return True
    if browser.action is Action.OPEN_BROWSER:
        return is_chrome_only(_bare(text))
    return bool(browser.site and _is_just_name(text, browser.site.aliases))


def _bare(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def _is_just_name(text: str, aliases) -> bool:
    bare = _bare(text)
    return bare in aliases or re.sub(r"^(?:the|my|a|an)\s+", "", bare) in aliases


_FOLDER_ONLY = re.compile(
    r"^(?:my\s+|the\s+)?(?:[\w.-]+\s+){0,2}(?:project\s+|projects\s+)?(?:folder|directory|project)$",
    re.IGNORECASE,
)


def is_yes(text: str) -> bool:
    """Strictly affirmative. Silence, noise, or anything unclear is not a yes."""
    return bool(_YES.search(text or "")) and not _NO.search(text or "")
