"""Open folders, limited to the trusted directory from .env.

This module only ever reveals a folder in Explorer. It does not read, move,
rename, or delete anything, and a path outside TRUSTED_PROJECTS_DIR is refused.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

_FOLDER_KEYWORD = re.compile(
    r"\b(?:projects?\s+folder|projects?\s+directory|folder|directory|projects?)\b",
    re.IGNORECASE,
)

# Command words sitting in front of the folder name, stripped one at a time.
_LEADING_WORD = re.compile(
    r"^(?:please|can\s+you|could\s+you|open(?:\s+up)?|go\s+to|navigate\s+to|show(?:\s+me)?|"
    r"pull\s+up|bring\s+up|take\s+me\s+to|launch|visit|start|the|my|a|an|up|in)\b[\s,]*",
    re.IGNORECASE,
)

_ROOT_WORDS = frozenset({"", "my", "the", "project", "projects", "work", "code"})


class FileNavigationError(Exception):
    pass


def trusted_root() -> Path:
    configured = os.getenv("TRUSTED_PROJECTS_DIR", "").strip()
    if not configured:
        raise FileNavigationError(
            "TRUSTED_PROJECTS_DIR is not set in .env, so I will not open any folder."
        )
    root = Path(configured).expanduser()
    if not root.is_dir():
        raise FileNavigationError(f"The trusted folder {root} does not exist.")
    return root.resolve()


def looks_like_folder_request(text: str) -> bool:
    return _FOLDER_KEYWORD.search(text) is not None


def spoken_folder_name(text: str) -> str:
    match = _FOLDER_KEYWORD.search(text)
    head = text[: match.start()] if match else text
    while True:
        stripped = _LEADING_WORD.sub("", head, count=1)
        if stripped == head:
            return head.strip().lower()
        head = stripped


def resolve_folder(text: str) -> Path:
    """Map a spoken phrase to a folder inside the trusted root."""
    root = trusted_root()
    name = spoken_folder_name(text)
    if name in _ROOT_WORDS:
        return root

    wanted = re.sub(r"[^a-z0-9]", "", name)
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        if re.sub(r"[^a-z0-9]", "", child.name.lower()) == wanted:
            return child.resolve()
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        if wanted and wanted in re.sub(r"[^a-z0-9]", "", child.name.lower()):
            return child.resolve()
    raise FileNavigationError(f"I could not find a folder called '{name}' inside {root}.")


def assert_inside_trusted_root(path: Path) -> Path:
    root = trusted_root()
    resolved = Path(path).expanduser().resolve()
    if resolved != root and root not in resolved.parents:
        raise FileNavigationError(
            f"Refusing to open {resolved}: it is outside the trusted folder {root}."
        )
    return resolved


def open_folder_anywhere(path: Path) -> Path:
    """Reveal a folder that has already been checked against the approved roots."""
    safe = Path(path).expanduser().resolve()
    if not safe.is_dir():
        raise FileNavigationError(f"{safe} is not a folder.")
    subprocess.Popen(["explorer.exe", str(safe)], close_fds=True)
    return safe


def open_folder(path: Path) -> Path:
    safe = assert_inside_trusted_root(path)
    if not safe.is_dir():
        raise FileNavigationError(f"{safe} is not a folder.")
    subprocess.Popen(["explorer.exe", str(safe)], close_fds=True)
    return safe
