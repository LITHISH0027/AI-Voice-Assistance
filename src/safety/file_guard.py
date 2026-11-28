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
    r"everything|data|disk|drive|lithish)\b"
    # A spoken file name is file context too: "delete local_stt.py" names no noun.
    r"|\b[\w-]+\.(?:py|md|txt|rst|json|ya?ml|toml|ini|cfg|csv|log|sql|sh|ps1|bat|js|ts|tsx|jsx"
    r"|html|css|scss|xml|env|ipynb|pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|svg|zip)\b",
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


def assert_within(path, root, action: str = "open") -> Path:
    """Canonical containment check, used before any path is opened.

    `resolve()` follows symlinks and junctions first, so a link inside the root
    that points outside it is refused rather than followed.
    """
    resolved = Path(path).expanduser().resolve()
    boundary = Path(root).expanduser().resolve()
    if resolved != boundary and boundary not in resolved.parents:
        raise FileSafetyError(f"Refusing to {action} {resolved}: it is outside {boundary}.")
    return resolved


# Opening an existing file is allowed; creating, writing, or replacing one is not.
WRITE_ACTIONS = ("create", "write", "edit", "overwrite", "save", "append", "rename", "move", "delete")


def assert_read_only(action: str) -> None:
    """Refuse any action that would change a file. There is no override here."""
    if action.lower() in WRITE_ACTIONS:
        raise FileSafetyError(
            f"Refusing to {action} anything: Thor only opens, reads, and lists files. "
            "Changing a file has to be done by you directly."
        )


def assert_never_destructive(path, action: str) -> None:
    """Always refuses. See the module docstring for why there is no override."""
    raise FileSafetyError(
        f"Refusing to {action} {path}: Thor never deletes, moves, renames, or "
        "overwrites files, under C:\\Lithish or anywhere else."
    )
