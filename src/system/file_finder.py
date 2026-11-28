"""Find a file or folder inside one approved project, by name or description.

Deterministic: the same request always ranks the same way, and no model is
involved. The search stays inside the given root, never follows a symlink or
junction out of it, skips dependency and build folders, and gives up politely on
folders it may not read. It only ever reads; nothing is created or changed.
"""

from __future__ import annotations

import os
import re
import time
import zipfile
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from src.safety.file_guard import FileSafetyError, assert_within

# Not worth searching, and slow: dependencies, build output, caches, model data.
SKIP_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", ".idea", ".vs", ".vscode-test", ".pytest_cache", ".mypy_cache",
        ".ruff_cache", ".tox", ".cache", "__pycache__", "node_modules", "site-packages",
        "venv", ".venv", "env", ".env.d", "dist", "build", "out", "target", "coverage",
        "htmlcov", ".next", ".nuxt", "models", "recordings", "egg-info", ".ipynb_checkpoints",
        # System and program folders, in case a root sits near them.
        "appdata", "windows", "program files", "program files (x86)", "programdata",
        "$recycle.bin", "system volume information", "onedrivetemp", ".git-credentials",
    }
)
# Documents are matched by name, and by their title and text where that can be
# read with the standard library alone.
DOCUMENT_SUFFIXES = frozenset({".pdf", ".docx", ".doc", ".pptx", ".xlsx", ".odt", ".rtf", ".epub"})
ZIP_DOCUMENTS = frozenset({".docx", ".pptx", ".xlsx", ".odt", ".epub"})
ZIP_PARTS = (
    "docProps/core.xml", "word/document.xml", "ppt/slides/slide1.xml",
    "xl/sharedStrings.xml", "meta.xml", "content.xml",
)
DEFAULT_BUDGET_S = 25.0
MAX_FILES = 40_000
MAX_DEPTH = 12
# Only these are read when matching a description, and only the first part of them.
READABLE_SUFFIXES = frozenset(
    {".py", ".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
     ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".sql", ".sh", ".ps1", ".bat", ".example"}
)
READ_BYTES = 1_200
DESCRIPTION_READS = 120

_STOPWORDS = frozenset(
    """a an the that which who whose is are was were be being been do does did for of to in on at by with
    from into about my our your his her its their this these those and or but if then than file files
    folder directory handles handle handling deals deal with code codes thing stuff please open show me
    where stored store stores stored saved keeps kept contains contain containing responsible used using
    use uses it i am currently work working script module program source main""".split()
)
_WORD = re.compile(r"[a-z0-9]+")
# "recording" and "recorder" are the same idea; without this, a file named
# recorder.py does not match a request about recording.
_SUFFIXES = ("ation", "tions", "tion", "sion", "ings", "ing", "ers", "er", "ed", "es", "s", "ly")


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def _stems(words) -> set[str]:
    return {_stem(w) for w in words}


@dataclass(frozen=True)
class Match:
    path: Path
    score: float
    reason: str
    is_dir: bool = False

    @property
    def name(self) -> str:
        return self.path.name


@dataclass(frozen=True)
class Query:
    filename: str = ""
    folder_hint: str = ""
    description: str = ""
    want_folder: bool = False
    extensions: tuple[str, ...] = field(default_factory=tuple)

    def __bool__(self) -> bool:
        return bool(self.filename or self.description or self.folder_hint)


@dataclass
class SearchResult:
    matches: list[Match]
    scanned: int = 0
    where: str = ""
    stopped_early: bool = False
    unreadable: list[str] = field(default_factory=list)
    truncated: bool = False
    by_name: bool = True

    @property
    def best(self) -> Match | None:
        return self.matches[0] if self.matches else None

    @property
    def confident(self) -> bool:
        """One clear winner, judged differently for a name and a description.

        A name was either matched or it was not, so it must score highly. A
        description can only ever be suggestive, so what matters is whether one
        candidate stands well clear of the rest.
        """
        if not self.matches:
            return False
        best = self.matches[0].score
        runner_up = self.matches[1].score if len(self.matches) > 1 else 0.0
        if self.by_name:
            return best >= 80 and best - runner_up >= 15
        return best >= 20 and (best >= 1.6 * runner_up or best - runner_up >= 25)


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1]


def _split_identifier(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
    return [w for w in _WORD.findall(spaced.lower()) if len(w) > 1]


def _walk(root: Path, deadline: float | None = None, should_stop=None):
    """List files and folders under `root`, skipping what is not worth reading.

    Bounded by file count, depth and a wall-clock deadline, and stoppable, so a
    search of a large folder can never run away.
    """
    files: list[Path] = []
    folders: list[Path] = []
    unreadable: list[str] = []
    truncated = False
    checked = 0

    def on_error(error: OSError) -> None:
        unreadable.append(getattr(error, "filename", None) or str(error))

    for current, dirnames, filenames in os.walk(root, onerror=on_error, followlinks=False):
        # Checked for every folder, so a long search stops promptly when the
        # time runs out or the assistant is shutting down.
        if deadline is not None and time.monotonic() > deadline:
            truncated = True
            break
        if should_stop is not None and should_stop():
            truncated = True
            break
        here = Path(current)
        try:
            depth = len(here.relative_to(root).parts)
        except ValueError:
            depth = MAX_DEPTH
        if depth >= MAX_DEPTH:
            dirnames[:] = []
        else:
            dirnames[:] = [
                d for d in dirnames
                if d.lower() not in SKIP_DIRS
                and not d.startswith(".")
                and not d.endswith(".egg-info")
                and not os.path.islink(here / d)
            ]
        folders.extend(here / d for d in dirnames)
        for name in filenames:
            files.append(here / name)
        checked += 1
        if len(files) >= MAX_FILES:
            truncated = True
            break
    return files, folders, len(files), unreadable, truncated


def _name_score(candidate: Path, filename: str, extensions: tuple[str, ...]) -> tuple[float, str]:
    name = candidate.name.lower()
    stem, suffix = candidate.stem.lower(), candidate.suffix.lower()
    wanted = filename.lower()
    wanted_stem = Path(wanted).stem if Path(wanted).suffix else wanted
    if extensions and suffix not in extensions:
        return 0.0, ""
    if name == wanted:
        return 100.0, "the name matches exactly"
    if stem == wanted_stem:
        return 94.0 if not Path(wanted).suffix else 88.0, "the file name matches"
    if name.startswith(wanted_stem) or stem.startswith(wanted_stem):
        return 74.0, f"the name starts with '{wanted_stem}'"
    if wanted_stem in name:
        return 62.0, f"the name contains '{wanted_stem}'"
    ratio = SequenceMatcher(None, stem, wanted_stem).ratio()
    if ratio >= 0.78:
        return 55.0 * ratio, f"the name is similar to '{wanted_stem}'"
    # A full name like "local_stt.py" was specific, so a loose word overlap with
    # "stt.py" is noise. Only an unqualified word like "parser" falls back to it.
    if not Path(wanted).suffix:
        shared = set(_split_identifier(candidate.stem)) & set(_words(wanted_stem))
        if shared:
            return 40.0, "the name shares the words " + ", ".join(sorted(shared))
    return 0.0, ""


def _folder_bonus(candidate: Path, root: Path, hint: str) -> tuple[float, str]:
    if not hint:
        return 0.0, ""
    parts = [p.lower() for p in candidate.relative_to(root).parts[:-1]]
    wanted = re.sub(r"[^a-z0-9]", "", hint.lower())
    for part in parts:
        flat = re.sub(r"[^a-z0-9]", "", part)
        if flat == wanted:
            return 30.0, f"it is in the '{part}' folder"
        if wanted and (wanted in flat or flat in wanted):
            return 16.0, f"it is in the '{part}' folder"
    return -45.0, ""  # demoted, not hidden, in case the hint was misheard


def _description_score(candidate: Path, root: Path, wanted: set[str]) -> tuple[float, str]:
    if not wanted:
        return 0.0, ""
    own = set(_split_identifier(candidate.stem))
    for part in candidate.relative_to(root).parts[:-1]:
        own |= set(_split_identifier(part))
    shared = _stems(wanted) & _stems(own)
    if not shared:
        return 0.0, ""
    score = 34.0 * len(shared) / len(wanted) + 10.0 * len(shared)
    return score, "its name mentions " + ", ".join(sorted(shared))


def _document_text(candidate: Path) -> str:
    """Title and some text from a document, using the standard library only."""
    suffix = candidate.suffix.lower()
    try:
        if suffix in ZIP_DOCUMENTS:
            pieces: list[str] = []
            with zipfile.ZipFile(candidate) as archive:
                names = set(archive.namelist())
                for part in ZIP_PARTS:
                    if part in names:
                        raw = archive.read(part)[:40_000].decode("utf-8", "replace")
                        pieces.append(re.sub(r"<[^>]+>", " ", raw))
            return " ".join(pieces)[:READ_BYTES * 3]
        if suffix == ".pdf":
            with candidate.open("rb") as handle:
                head = handle.read(60_000)
            # Only the document title, and only when it is stored as plain text.
            found = re.search(rb"/Title\s*\(([^)\\]{1,200})\)", head)
            return found.group(1).decode("utf-8", "replace") if found else ""
    except (OSError, zipfile.BadZipFile, ValueError):
        return ""
    return ""


def _content_score(candidate: Path, wanted: set[str]) -> tuple[float, str]:
    suffix = candidate.suffix.lower()
    if suffix in DOCUMENT_SUFFIXES:
        head = _document_text(candidate)
        if not head:
            return 0.0, ""
    elif suffix in READABLE_SUFFIXES:
        try:
            with candidate.open("r", encoding="utf-8", errors="replace") as handle:
                head = handle.read(READ_BYTES)
        except OSError:
            return 0.0, ""
    else:
        return 0.0, ""
    shared = _stems(wanted) & _stems(_words(head))
    if not shared:
        return 0.0, ""
    score = 40.0 * len(shared) / len(wanted)
    return score, "it describes itself as handling " + ", ".join(sorted(shared))


def search(
    query: Query,
    root: Path,
    limit: int = 6,
    budget_s: float | None = None,
    should_stop=None,
) -> SearchResult:
    """Rank files (or folders) in `root` against the request."""
    root = assert_within(root, root, "search")
    if not root.is_dir():
        raise FileSafetyError(f"{root} is not a folder I can search.")
    deadline = time.monotonic() + (budget_s if budget_s is not None else DEFAULT_BUDGET_S)
    files, folders, scanned, unreadable, truncated = _walk(root, deadline, should_stop)
    candidates = folders if query.want_folder else files
    if query.extensions:
        candidates = [c for c in candidates if c.suffix.lower() in query.extensions]
    wanted_words = set(_words(query.description))
    scored: list[Match] = []

    reads_content = bool(wanted_words) and not query.want_folder

    for candidate in candidates:
        reasons: list[str] = []
        score = 0.0
        matched_name = False
        if query.filename:
            score, reason = (
                _folder_name_score(candidate, query.filename)
                if query.want_folder
                else _name_score(candidate, query.filename, query.extensions)
            )
            if score <= 0:
                continue
            matched_name = True
            reasons.append(reason)
        if wanted_words:
            extra, reason = _description_score(candidate, root, wanted_words)
            if extra:
                score += extra
                reasons.append(reason)
            elif not matched_name and not (
                reads_content
                and candidate.suffix.lower() in (READABLE_SUFFIXES | DOCUMENT_SUFFIXES)
            ):
                continue  # nothing in the name, and nothing readable to check
        if query.folder_hint and not query.want_folder:
            bonus, reason = _folder_bonus(candidate, root, query.folder_hint)
            score += bonus
            if reason:
                reasons.append(reason)
        scored.append(Match(candidate, score, "; ".join(r for r in reasons if r), query.want_folder))

    # Reading files is the slow part, so it is bounded and done in the order most
    # likely to pay off: the strongest name matches, then the shallowest paths.
    if reads_content:
        scored.sort(key=lambda m: (-m.score, len(m.path.parts), str(m.path).lower()))
        rescored: list[Match] = []
        for index, match in enumerate(scored):
            if index < DESCRIPTION_READS:
                extra, reason = _content_score(match.path, wanted_words)
                if extra:
                    joined = "; ".join(r for r in (match.reason, reason) if r)
                    match = Match(match.path, match.score + extra, joined, match.is_dir)
            rescored.append(match)
        scored = rescored

    scored = [m for m in scored if m.score > 0]
    scored.sort(key=lambda m: (-m.score, len(m.path.parts), str(m.path).lower()))
    return SearchResult(
        matches=scored[:limit],
        scanned=scanned,
        unreadable=unreadable,
        truncated=truncated,
        by_name=bool(query.filename),
        where=root.name,
        stopped_early=truncated,
    )


def search_roots(
    query: Query,
    roots,
    limit: int = 6,
    budget_s: float = DEFAULT_BUDGET_S,
    should_stop=None,
) -> SearchResult:
    """Search approved folders in order, stopping as soon as one is convincing.

    The whole search shares one time budget, so adding roots cannot make Thor
    hang; roots it never reached are reported rather than silently skipped.
    """
    deadline = time.monotonic() + budget_s
    combined = SearchResult(matches=[], scanned=0, where="", by_name=bool(query.filename))
    searched: list[str] = []
    for root in roots:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or (should_stop is not None and should_stop()):
            combined.stopped_early = True
            break
        try:
            result = search(query, root.path, limit, budget_s=remaining, should_stop=should_stop)
        except FileSafetyError:
            continue
        searched.append(root.label)
        combined.scanned += result.scanned
        combined.unreadable.extend(result.unreadable)
        combined.stopped_early = combined.stopped_early or result.stopped_early
        if result.matches:
            seen = {m.path for m in combined.matches}
            combined.matches.extend(m for m in result.matches if m.path not in seen)
            combined.matches.sort(key=lambda m: (-m.score, len(m.path.parts), str(m.path).lower()))
            combined.matches = combined.matches[:limit]
            combined.where = ", ".join(searched)
            if combined.confident:
                return combined
    combined.where = ", ".join(searched)
    return combined


def _folder_name_score(candidate: Path, filename: str) -> tuple[float, str]:
    name = candidate.name.lower()
    wanted = re.sub(r"[^a-z0-9]", "", filename.lower())
    flat = re.sub(r"[^a-z0-9]", "", name)
    if flat == wanted:
        return 100.0, "the folder name matches exactly"
    if flat.startswith(wanted) or wanted in flat:
        return 70.0, f"the folder name contains '{filename}'"
    ratio = SequenceMatcher(None, flat, wanted).ratio()
    if ratio >= 0.8:
        return 55.0 * ratio, f"the folder name is similar to '{filename}'"
    return 0.0, ""
