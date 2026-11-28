"""Hard refusal of destructive file operations.

No code path in this project deletes, moves, renames, or overwrites a file or
folder — `src/system/file_navigation.py` only ever reveals a folder in Explorer.
This module exists so that stays true: it gives the router a way to recognise a
destructive-sounding request and refuse it by name, instead of letting it fall
through to a generic "I did not understand" or, worse, being misread as a
request to open the folder it names.

`assert_never_destructive` is a hard stop with no bypass. If a future feature
genuinely needs to modify files, it must add its own explicit, separately
reviewed confirmation flow — this function is deliberately not it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

DEFAULT_PROTECTED_ROOT = r"C:\Lithish"

_SHELL_PATTERN = re.compile(
    r"\brm\b\s*(?:-|/)|\brmdir\b|\brd\b\s|\bdel\b\s|\berase\b\s*/|"
    r"remove-item|format\s+[a-z]:|format\s+(?:the\s+)?disk",
    re.IGNORECASE,
)

_DESTRUCTIVE_VERB = re.compile(
    r"\b(?:delete|remove|erase|wipe|destroy|trash|shred|overwrite|rename|relocate|get\s+rid\s+of|throw\s+(?:away|out)|"
    r"clean\s*(?:up|out)|clear\s*out|empty)\b|\bmove\b(?!\s+(?:on|forward|the\s+mouse))",
    re.IGNORECASE,
)

_FILE_CONTEXT = re.compile(
    r"\b(file|files|folder|folders|director(?:y|ies)|project|projects|"
    r"everything|data|disk|drive|lithish)\b",
    re.IGNORECASE,
)

SAFETY_MESSAGE = (
    "I will not delete, move, rename, or overwrite anything, especially under "
    "C:\\Lithish. I can open, read, search, or list files, but a change like that "
    "has to be done by you directly."
)


class FileSafetyError(Exception):
    pass


def mentions_destructive_file_action(text: str) -> bool:
    """True for an instruction that would delete, move, rename, or overwrite."""
    if _SHELL_PATTERN.search(text):
        return True
    return bool(_DESTRUCTIVE_VERB.search(text) and _FILE_CONTEXT.search(text))


def protected_root() -> Path:
    configured = os.getenv("TRUSTED_PROJECTS_DIR", "").strip() or DEFAULT_PROTECTED_ROOT
    return Path(configured).expanduser()


def assert_never_destructive(path, action: str) -> None:
    """Always refuses. See the module docstring for why there is no override."""
    raise FileSafetyError(
        f"Refusing to {action} {path}: Thor never deletes, moves, renames, or "
        "overwrites files, under C:\\Lithish or anywhere else."
    )
