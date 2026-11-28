"""Open an existing file, preferring the VS Code window that is already open.

`code -r` reuses the most recent window, so the current project stays loaded
instead of a second window appearing. Nothing is ever created or written: the
file must already exist, and the path is validated by the caller first.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from src.safety.file_guard import FileSafetyError, assert_read_only
from src.system.applications import APPS_BY_KEY, ApplicationError, resolve_executable

# Files VS Code is the sensible choice for. Anything else opens in its usual app.
CODE_SUFFIXES = frozenset(
    {".py", ".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env",
     ".example", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".scss", ".sql", ".sh", ".ps1",
     ".bat", ".xml", ".csv", ".log", ".gitignore", ".ipynb", ""}
)


def prefers_vscode(path: Path) -> bool:
    choice = os.getenv("FILE_OPENER", "").strip().lower()
    if choice in ("default", "shell"):
        return False
    if choice == "vscode":
        return True
    return path.suffix.lower() in CODE_SUFFIXES


def open_file(path: Path, action: str = "open") -> str:
    """Open an existing file. Returns which application was used."""
    assert_read_only(action)
    target = Path(path)
    if not target.is_file():
        raise FileSafetyError(f"{target} is not a file I can open.")
    if prefers_vscode(target):
        try:
            executable = resolve_executable(APPS_BY_KEY["vscode"])
        except ApplicationError:
            executable = None
        if executable:
            # -r reuses the open window, so the current project is preserved.
            subprocess.Popen([executable, "-r", str(target)], close_fds=True)
            return "VS Code"
    try:
        os.startfile(str(target))  # noqa: S606 - a validated path, no shell involved
    except OSError as exc:
        raise FileSafetyError(f"Windows could not open {target}: {exc}") from exc
    return "its usual application"
