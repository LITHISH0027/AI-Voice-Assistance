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
from src.llm.client import LLMInvalidResponse, chat
from src.system.applications import APPS_BY_KEY

ACTIONS = ("open_app", "open_website", "open_folder", "open_browser", "answer", "unsupported")

_SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": list(ACTIONS)}, "target": {"type": "string"}},
    "required": ["action", "target"],
}

_FOLDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,59}")

_SECRET = re.compile(
    r"\b(?:password|passcode|passphrase|pin|otp|cvv)\s+is\b|\bsk-[A-Za-z0-9_-]{16,}|\b\d{13,19}\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Interpretation:
    action: str
    target: str = ""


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
        "open_browser: target is empty.\n"
        "answer: a question or a request for information or text. target is empty.\n"
        "unsupported: anything else, including deleting, moving, changing, installing, "
        "running commands, sending messages, or gibberish. target is empty."
    )


def interpret(text: str) -> Interpretation:
    return validate(chat(_system_prompt(), text, max_tokens=60, schema=_SCHEMA))


def validate(reply: str) -> Interpretation:
    try:
        data = json.loads(reply)
        action, target = data["action"], data.get("target") or ""
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise LLMInvalidResponse("The model did not return a usable answer.") from exc
    if action not in ACTIONS or not isinstance(target, str):
        raise LLMInvalidResponse("The model proposed an action Thor does not support.")
    target = target.strip()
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
    return Interpretation(action, target)
