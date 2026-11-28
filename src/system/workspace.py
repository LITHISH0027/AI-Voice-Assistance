"""Work out which project Thor should search, reading only, never writing.

Priority, as the feature was specified:
 1. THOR_WORKSPACE from .env, when it points inside the protected root.
 2. The folder of the last active VS Code window, when it is inside that root.
 3. Nothing, so the caller asks which project to use.

VS Code's own state files are read with a copy-and-parse that tolerates any
corruption or locking; nothing here modifies them. The recently used file list
is best-effort: it is navigation history, not the live editor, so the caller
must confirm it with the user rather than assume it.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from src.safety.file_guard import FileSafetyError, assert_within, protected_root

_CODE_USER = "Code/User"
_SKIP_PROJECT_DIRS = frozenset({"downloads", "wallpaper", "program files", "archive", "pdf", "song"})


@dataclass(frozen=True)
class Workspace:
    root: Path
    source: str  # how it was found, shown to the user


def _code_dir() -> Path | None:
    appdata = os.getenv("APPDATA", "").strip()
    if not appdata:
        return None
    folder = Path(appdata) / _CODE_USER
    return folder if folder.is_dir() else None


def _path_from_uri(uri: str) -> Path | None:
    if not isinstance(uri, str) or not uri.startswith("file:"):
        return None
    path = unquote(urlsplit(uri).path).lstrip("/")
    return Path(path) if path else None


def configured_workspace() -> Path | None:
    raw = os.getenv("THOR_WORKSPACE", "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = protected_root() / candidate
    try:
        resolved = assert_within(candidate, protected_root(), "search")
    except FileSafetyError:
        return None
    return resolved if resolved.is_dir() else None


_last_known: Path | None = None


def vscode_workspace() -> Path | None:
    """The folder of the last active VS Code window, if it is a trusted project.

    VS Code rewrites this file while it runs, so a read can land mid-replacement.
    That is retried, and a previously detected folder is reused rather than
    making the user pick a project again over a momentary failure.
    """
    global _last_known
    folder = _code_dir()
    if folder is None:
        return _last_known
    state: dict = {}
    for attempt in range(3):
        try:
            state = json.loads((folder / "globalStorage" / "storage.json").read_text(encoding="utf-8"))
            break
        except (OSError, ValueError, AttributeError):
            if attempt < 2:
                time.sleep(0.15)
    windows = state.get("windowsState", {}) if isinstance(state, dict) else {}

    # The focused window may have no folder at all, for instance an empty window
    # or one showing a single file, so the other open windows are considered too.
    active = _trusted_folder((windows.get("lastActiveWindow") or {}).get("folder"))
    if active is not None:
        _last_known = active
        return active

    others = []
    for window in windows.get("openedWindows") or []:
        candidate = _trusted_folder((window or {}).get("folder") if isinstance(window, dict) else None)
        if candidate is not None and candidate not in others:
            others.append(candidate)
    if len(others) == 1:  # several open projects is a real ambiguity: let the caller ask
        _last_known = others[0]
        return others[0]
    return _last_known


def _trusted_folder(uri) -> Path | None:
    candidate = _path_from_uri(uri or "")
    if candidate is None:
        return None
    try:
        resolved = assert_within(candidate, protected_root(), "search")
    except FileSafetyError:
        return None  # a VS Code window elsewhere is not ours to search
    return resolved if resolved.is_dir() else None


def detect() -> Workspace | None:
    configured = configured_workspace()
    if configured is not None:
        return Workspace(configured, "THOR_WORKSPACE in .env")
    detected = vscode_workspace()
    if detected is not None:
        return Workspace(detected, "the project open in VS Code")
    return None


def projects(limit: int = 12) -> list[Path]:
    """Candidate project folders directly inside the protected root."""
    root = protected_root()
    try:
        found = [
            entry
            for entry in sorted(root.iterdir(), key=lambda p: p.name.lower())
            if entry.is_dir() and not entry.name.startswith(".") and entry.name.lower() not in _SKIP_PROJECT_DIRS
        ]
    except OSError:
        return []
    return found[:limit]


def _read_sqlite_value(database: Path, key: str) -> str | None:
    """Read one key from a VS Code state database without touching the original."""
    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch) / "state.vscdb"
        try:
            shutil.copy2(database, copy)
            connection = sqlite3.connect(f"file:{copy}?mode=ro", uri=True)
        except (OSError, sqlite3.Error):
            return None
        try:
            row = connection.execute("select value from ItemTable where key=?", (key,)).fetchone()
        except sqlite3.Error:
            return None
        finally:
            connection.close()
    if not row or row[0] is None:
        return None
    value = row[0]
    return value if isinstance(value, str) else bytes(value).decode("utf-8", "replace")


def recent_files(workspace: Path, limit: int = 8) -> list[Path]:
    """Files recently open in VS Code for this workspace, most recent first.

    Best-effort only: this is VS Code's navigation history, so the first entry is
    usually but not always the file being edited.
    """
    folder = _code_dir()
    if folder is None:
        return []
    wanted = str(workspace).lower().replace("\\", "/")
    storage = folder / "workspaceStorage"
    found: list[Path] = []
    try:
        candidates = sorted(storage.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    for entry in candidates:
        try:
            marker = (entry / "workspace.json").read_text(encoding="utf-8")
        except (OSError, ValueError):
            continue
        if wanted not in unquote(marker).lower().replace("\\", "/"):
            continue
        raw = _read_sqlite_value(entry / "state.vscdb", "history.entries")
        try:
            entries = json.loads(raw) if raw else []
        except ValueError:
            entries = []
        for item in entries if isinstance(entries, list) else []:
            uri = (item or {}).get("editor", {}).get("resource") if isinstance(item, dict) else None
            path = _path_from_uri(uri or "")
            if path is None:
                continue
            try:
                resolved = assert_within(path, workspace, "open")
            except FileSafetyError:
                continue
            if resolved.is_file() and resolved not in found:
                found.append(resolved)
            if len(found) >= limit:
                return found
        break  # only the newest matching workspace store
    return found
