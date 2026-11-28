"""The folders Thor is allowed to search, in the order it searches them.

The project open in VS Code comes first, then the user's own document folders.
System and program folders are never searched, and nothing outside this list can
be opened. Extra folders can be added with THOR_SEARCH_ROOTS in .env.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src.safety.file_guard import FileSafetyError, assert_within, protected_root
from src.system import workspace

# Folders that are never searched or opened, even if they sit inside a root.
FORBIDDEN_NAMES = frozenset(
    {
        "windows", "program files", "program files (x86)", "programdata", "appdata",
        "$recycle.bin", "system volume information", "recovery", "perflogs",
        "local settings", "application data", "intel", "nvidia", "msocache",
    }
)
# Standard user folders worth searching, if they exist.
USER_FOLDER_NAMES = ("Documents", "Downloads", "Desktop", "Pictures", "Music", "Videos")


@dataclass(frozen=True)
class Root:
    path: Path
    label: str


def system_roots() -> tuple[Path, ...]:
    """Folders that belong to Windows, never to the user."""
    names = ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData")
    found = []
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            try:
                found.append(Path(value).resolve())
            except OSError:
                continue
    return tuple(found)


def is_system_path(path) -> bool:
    candidate = Path(path)
    return any(candidate == root or root in candidate.parents for root in system_roots())


def _usable(path: Path) -> bool:
    """A folder Thor may search. Judged by what it is, not what it sits under:
    an approved root may legitimately live anywhere the user put it."""
    try:
        if not path.is_dir():
            return False
    except OSError:
        return False
    return not is_system_path(path)


def _configured_extra() -> list[Root]:
    raw = os.getenv("THOR_SEARCH_ROOTS", "").strip()
    roots: list[Root] = []
    for piece in raw.replace(",", ";").split(";"):
        candidate = piece.strip().strip('"')
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if _usable(path):
            roots.append(Root(path.resolve(), f"your configured folder {path.name}"))
    return roots


def user_roots() -> list[Root]:
    """Documents, Downloads, Desktop and similar, including inside OneDrive."""
    home = Path(os.getenv("USERPROFILE") or Path.home())
    roots: list[Root] = []
    bases = [home]
    try:
        bases += [child for child in home.iterdir() if child.name.lower().startswith("onedrive")]
    except OSError:
        pass
    for base in bases:
        for name in USER_FOLDER_NAMES:
            candidate = base / name
            if _usable(candidate):
                label = name.lower() if base == home else f"{name.lower()} in {base.name}"
                roots.append(Root(candidate.resolve(), label))
    return roots


def project_root() -> Root | None:
    """The protected projects folder, searched after the active project."""
    try:
        root = protected_root()
    except FileSafetyError:
        return None
    return Root(root, f"your projects folder {root.name}") if _usable(root) else None


def approved_roots(include_workspace: bool = True) -> list[Root]:
    """Every folder Thor may search, nearest context first, without duplicates."""
    roots: list[Root] = []
    if include_workspace:
        detected = workspace.detect()
        if detected is not None:
            roots.append(Root(detected.root, f"the project {detected.root.name}"))
    roots.extend(_configured_extra())
    roots.extend(user_roots())
    projects = project_root()
    if projects is not None:
        roots.append(projects)

    unique: list[Root] = []
    for root in roots:
        if not any(root.path == seen.path for seen in unique):
            unique.append(root)
    return unique


def assert_openable(path) -> Path:
    """Allow opening only inside an approved root. Returns the canonical path."""
    roots = approved_roots()
    resolved = Path(path).expanduser().resolve()
    if is_system_path(resolved):
        raise FileSafetyError(f"Refusing to open {resolved}: it belongs to Windows.")
    for root in roots:
        try:
            inside = assert_within(resolved, root.path, "open")
        except FileSafetyError:
            continue
        # Checked below the root, so an approved folder that happens to live
        # under a name like AppData still works, while Thor will not descend
        # into a system folder found inside it.
        buried = [part for part in inside.relative_to(root.path).parts if part.lower() in FORBIDDEN_NAMES]
        if buried:
            raise FileSafetyError(f"Refusing to open {resolved}: it is inside {buried[0]}.")
        return inside
    where = ", ".join(root.path.name for root in roots[:4]) or "any approved folder"
    raise FileSafetyError(
        f"Refusing to open {resolved}: it is outside the folders I may use ({where})."
    )
