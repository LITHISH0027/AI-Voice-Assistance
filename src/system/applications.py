"""Launch desktop applications from an explicit registry.

Spoken text is never passed to a shell. A command only launches something if it
matches an entry here and the executable is found on this machine.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class ApplicationError(Exception):
    pass


@dataclass(frozen=True)
class App:
    key: str
    name: str
    aliases: tuple[str, ...]
    candidates: tuple[str, ...]


APPS: tuple[App, ...] = (
    App(
        key="vscode",
        name="VS Code",
        aliases=("vs code", "vscode", "visual studio code", "code editor", "the editor"),
        candidates=(
            r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe",
            r"%PROGRAMFILES%\Microsoft VS Code\Code.exe",
            "code.cmd",
            "code",
        ),
    ),
    App(
        key="notepad",
        name="Notepad",
        aliases=("notepad", "note pad", "text editor"),
        candidates=(r"%WINDIR%\system32\notepad.exe", "notepad.exe"),
    ),
    App(
        key="explorer",
        name="File Explorer",
        aliases=("file explorer", "explorer", "windows explorer", "my files"),
        candidates=(r"%WINDIR%\explorer.exe", "explorer.exe"),
    ),
    App(
        key="calculator",
        name="Calculator",
        aliases=("calculator", "calc"),
        candidates=(r"%WINDIR%\system32\calc.exe", "calc.exe"),
    ),
    App(
        key="terminal",
        name="Windows Terminal",
        aliases=("windows terminal", "terminal", "powershell"),
        candidates=(
            r"%LOCALAPPDATA%\Microsoft\WindowsApps\wt.exe",
            "wt.exe",
            r"%WINDIR%\system32\WindowsPowerShell\v1.0\powershell.exe",
        ),
    ),
    App(
        key="settings",
        name="Windows Settings",
        aliases=("windows settings", "system settings"),
        candidates=("ms-settings:",),
    ),
)

APPS_BY_KEY = {app.key: app for app in APPS}


def find_app(phrase: str) -> tuple[App, ...]:
    """Longest-alias match, like the website registry. Several means ambiguous."""
    text = re.sub(r"[^a-z0-9]", " ", phrase.lower())
    best_len, matched = 0, []
    for app in APPS:
        for alias in app.aliases:
            if len(alias) < best_len or not re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text):
                continue
            if len(alias) > best_len:
                best_len, matched = len(alias), []
            if app not in matched:
                matched.append(app)
    return tuple(matched)


def resolve_executable(app: App) -> str:
    for candidate in app.candidates:
        if candidate.endswith(":"):
            return candidate  # shell protocol, e.g. ms-settings:
        expanded = os.path.expandvars(candidate)
        if "%" not in expanded and Path(expanded).is_file():
            return expanded
        found = shutil.which(expanded)
        if found:
            return found
    raise ApplicationError(f"I could not find {app.name} installed on this computer.")


def launch(app: App) -> str:
    target = resolve_executable(app)
    try:
        if target.endswith(":"):
            os.startfile(target)  # noqa: S606 - fixed protocol string from the registry
        else:
            subprocess.Popen([target], close_fds=True)
    except OSError as exc:
        raise ApplicationError(f"{app.name} would not start: {exc}") from exc
    return app.name
