"""Ask the local model what a loosely worded request means, then validate it.

The model can only name an action from a fixed list and a target from an
allowlist. It never supplies a command, a path, a URL, or code, and nothing it
says is executed here: the caller confirms with the user and uses the existing
handlers.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from src.browser.websites import SITES_BY_KEY
from src.llm.client import LLMError, LLMInvalidResponse, chat
from src.system.applications import APPS_BY_KEY

ACTIONS = (
    "open_app", "open_website", "open_folder", "open_browser",
    "open_file", "open_current_file", "answer", "unsupported",
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "target": {"type": "string"},
        "folder_hint": {"type": "string"},
        "description": {"type": "string"},
    },
    "required": ["action", "target"],
}

# A file or folder name only. No separators, no drive letters, no "..", so the
# model can never point at a path of its own choosing.
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,79}")
_DESCRIPTION_LIMIT = 160

_FOLDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,59}")

_SECRET = re.compile(
    r"\b(?:password|passcode|passphrase|pin|otp|cvv)\s+is\b|\bsk-[A-Za-z0-9_-]{16,}|\b\d{13,19}\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Interpretation:
    action: str
    target: str = ""
    folder_hint: str = ""
    description: str = ""


def contains_secret(text: str) -> bool:
    """True when the text appears to carry an actual credential or card number."""
    return _SECRET.search(text) is not None


def _system_prompt() -> str:
    apps = ", ".join(f"{a.key} ({a.name})" for a in APPS_BY_KEY.values())
    sites = ", ".join(f"{s.key} ({s.name})" for s in SITES_BY_KEY.values())
    return (
        "Classify the user's request for a desktop assistant. Reply with JSON only.\n"
        f"open_app: target is one of: {apps}.\n"
        f"open_website: target is one of: {sites}. Gemini is Google's AI; ChatGPT is OpenAI's; "
        "Claude is Anthropic's.\n"
        "open_folder: target is a project folder name, or empty for the main projects folder.\n"
        "open_file: the user wants a file opened. target is the file name if they said one "
        "(never a path), folder_hint is a folder they named, description is what the file does.\n"
        "open_current_file: the file the user is working on right now. target is empty.\n"
        "open_browser: target is empty.\n"
        "answer: a question or a request for information or text. target is empty.\n"
        "unsupported: anything else, including deleting, moving, changing, installing, "
        "running commands, sending messages, or gibberish. target is empty."
    )


_RANK_SCHEMA = {
    "type": "object",
    "properties": {"choice": {"type": "integer"}},
    "required": ["choice"],
}


def rank_candidates(description: str, labels: list[str]) -> int | None:
    """Ask the model which of these candidates best fits, by number.

    It sees only the shortlist Thor already found and answers with an index, so
    it can neither name a file of its own nor reach the filesystem. Returns None
    if it is unavailable or answers with anything other than a listed number.
    """
    if not labels:
        return None
    listing = "\n".join(f"{number}: {label}" for number, label in enumerate(labels, 1))
    system = (
        "Choose which numbered item best matches what the user is looking for. "
        "Reply with JSON only, as {\"choice\": <number>}. Use 0 if none fit."
    )
    try:
        reply = chat(system, f"Looking for: {description}\n{listing}", max_tokens=20, schema=_RANK_SCHEMA)
        choice = json.loads(reply).get("choice")
    except (LLMError, ValueError, AttributeError, TypeError):
        return None
    if isinstance(choice, bool) or not isinstance(choice, int):
        return None
    return choice - 1 if 1 <= choice <= len(labels) else None


def interpret(text: str) -> Interpretation:
    return validate(chat(_system_prompt(), text, max_tokens=60, schema=_SCHEMA))


def validate(reply: str) -> Interpretation:
    try:
        data = json.loads(reply)
        action, target = data["action"], data.get("target") or ""
        hint, description = data.get("folder_hint") or "", data.get("description") or ""
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LLMInvalidResponse("The model did not return a usable answer.") from exc
    if action not in ACTIONS or not isinstance(target, str):
        raise LLMInvalidResponse("The model proposed an action Thor does not support.")
    if not isinstance(hint, str) or not isinstance(description, str):
        raise LLMInvalidResponse("The model proposed a file request Thor will not use.")
    target = target.strip()
    hint, description = hint.strip(), " ".join(description.split())[:_DESCRIPTION_LIMIT]
    if action == "open_file":
        for value in (target, hint):
            if value and not _SAFE_NAME.fullmatch(value):
                raise LLMInvalidResponse("The model proposed a file name Thor will not use.")
        if not (target or description):
            raise LLMInvalidResponse("The model did not say which file to open.")
    if action not in ("open_file",):
        hint, description = "", ""
    if action == "open_current_file":
        target = ""
    if action == "open_folder":
        # "my project folder" means the main folder, not one called that.
        target = re.sub(r"^(?:(?:my|the)\s+)+|\s*\b(?:projects?\s+)?folder$|^projects?$", "", target, flags=re.IGNORECASE).strip()
    if action == "open_app" and target not in APPS_BY_KEY:
        raise LLMInvalidResponse("The model proposed an application that is not on the allowlist.")
    if action == "open_website" and target not in SITES_BY_KEY:
        raise LLMInvalidResponse("The model proposed a website that is not on the allowlist.")
    if action == "open_folder" and target and not _FOLDER_NAME.fullmatch(target):
        raise LLMInvalidResponse("The model proposed a folder name Thor will not use.")
    if action in ("open_browser", "answer", "unsupported"):
        target = ""
    return Interpretation(action, target, hint, description)
