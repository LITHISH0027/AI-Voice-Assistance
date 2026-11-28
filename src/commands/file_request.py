"""Read a spoken request for a file or folder, without using a model.

Covers the shapes people actually say: a bare file name, a name plus a folder
hint, a description of what the file does, and "the file I am working on". The
local model is only needed for wordings this does not recognise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.browser.websites import SITES
from src.system.applications import APPS
from src.system.file_finder import Query

# Dictated file names arrive as "local stt dot py" or "local_stt.py".
_SPOKEN_PUNCTUATION = (
    (r"\s+dot\s+", "."),
    (r"\s+underscore\s+", "_"),
    (r"\s+(?:dash|hyphen|minus)\s+", "-"),
    (r"\s+slash\s+", "/"),
)
_EXTENSIONS = (
    "py|md|txt|rst|json|ya?ml|toml|ini|cfg|csv|log|sql|sh|ps1|bat|js|ts|tsx|jsx|html|css|scss|xml|"
    "env|ipynb|pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|svg|zip"
)
_FILENAME = re.compile(rf"\b(?P<name>[\w][\w.\-]*\.(?:{_EXTENSIONS}))\b", re.IGNORECASE)
_NAMED = re.compile(
    r"\b(?:file|script|module|document)\s+(?:called|named|whose name is)\s+(?P<name>[\w][\w.\-]*)",
    re.IGNORECASE,
)
_FOLDER_HINT = re.compile(
    r"\b(?:in|inside|under|from|within)\s+(?:the\s+|my\s+|a\s+)?(?P<hint>[\w][\w .\-]{0,40}?)\s+"
    r"(?:folder|directory|package|module)\b",
    re.IGNORECASE,
)
_DESCRIBED_FILE = re.compile(
    r"\b(?:the\s+)?(?P<kind>file|script|module|document|folder|directory|test|config|setting|log)s?\s+"
    r"(?:that|which|where|responsible for|for|handling|dealing with|with)\s+(?P<description>.+)$",
    re.IGNORECASE,
)
# "file" and "folder" say which kind of thing; anything else is also a clue to
# match on, so "the tests for the router" prefers test_router.py.
_GENERIC_KINDS = frozenset({"file", "script", "module", "document", "folder", "directory"})
_CURRENT_FILE = re.compile(
    r"\b(?:the\s+)?(?:file|one|script)?\s*(?:i(?:'m|\s+am)\s+(?:currently\s+)?(?:working\s+on|editing|in)"
    r"|(?:currently\s+|now\s+)?(?:open|active|current)\s+(?:file|tab|editor|document))",
    re.IGNORECASE,
)
_WANTS_FOLDER = re.compile(r"\b(?:folder|directory)\b", re.IGNORECASE)
# "open the tts file", "open the recorder script": a name with no extension.
_BARE_NAME = re.compile(
    r"\b(?:the\s+|my\s+|a\s+)?(?P<name>[\w][\w.\-]{1,40})\s+"
    r"(?:file|script|module|document|source)\b",
    re.IGNORECASE,
)
_DOCUMENT_TYPES = {
    "pdf": (".pdf",), "word": (".docx", ".doc"), "docx": (".docx", ".doc"), "doc": (".docx", ".doc"),
    "excel": (".xlsx", ".xls", ".csv"), "xlsx": (".xlsx", ".xls"), "spreadsheet": (".xlsx", ".xls", ".csv"),
    "powerpoint": (".pptx", ".ppt"), "pptx": (".pptx", ".ppt"), "slides": (".pptx", ".ppt"),
    "text": (".txt", ".md"), "txt": (".txt",), "python": (".py",), "notebook": (".ipynb",),
}
# A following noun is matched by lookahead, so only the type word is removed and
# "the Python file that records audio" still reads as a description of a file.
_NOUN_AHEAD = r"(?=\s+(?:file|document|script|module|sheet|deck)s?\b)"
# These name a format on their own.
_STANDALONE_TYPE = re.compile(
    r"\b(?P<type>pdf|docx|xlsx|pptx|ipynb|spreadsheet|powerpoint|notebook)\b", re.IGNORECASE
)
# These are ordinary words too, so they only count when a noun follows.
_QUALIFIED_TYPE = re.compile(
    r"\b(?P<type>word|excel|text|txt|python|doc|slides)\b" + _NOUN_AHEAD, re.IGNORECASE
)
_TOPIC = re.compile(
    r"\b(?:about|regarding|concerning|on\s+the\s+topic\s+of|to\s+do\s+with|for)\s+(?P<topic>.+)$",
    re.IGNORECASE,
)
_CALLED = re.compile(r"\b(?:called|named|titled)\s+(?P<name>[\w][\w.\- ]{0,60})", re.IGNORECASE)
# "somewhere on my system" means do not stop at the current project.
_ANYWHERE = re.compile(
    r"\b(?:somewhere|anywhere|on\s+my\s+(?:system|computer|machine|pc|laptop|drive)|"
    r"in\s+my\s+(?:system|computer|machine|files)|across\s+my\s+files)\b",
    re.IGNORECASE,
)
_PREAMBLE = re.compile(
    r"^.*?\b(?:find|locate|search\s+for|look\s+for|open|show\s+me|bring\s+up|pull\s+up)\s+(?:and\s+open\s+)?",
    re.IGNORECASE | re.DOTALL,
)

_RESERVED = frozenset(
    {alias for app in APPS for alias in app.aliases}
    | {alias for site in SITES for alias in site.aliases}
    | {"this", "that", "it", "my", "the", "a", "an", "new", "another", "same", "current", "project", "one"}
)


def _is_reserved(name: str) -> bool:
    """A name that means an application, a website, or nothing in particular."""
    return name.strip().lower() in _RESERVED
_LEAD_IN = re.compile(
    r"^\s*(?:(?:hey|ok|okay|thor)[\s,]+)*"
    r"(?:(?:please|can\s+you|could\s+you|would\s+you|i\s+want\s+to)\s+)*"
    r"(?:open(?:\s+up)?|show(?:\s+me)?|bring\s+up|pull\s+up|find|locate|go\s+to|navigate\s+to|edit|view|display)\s+",
    re.IGNORECASE,
)
# "in my current project" says where to look, not what to look for.
_THIS_PROJECT = re.compile(
    r"[\s,]*\b(?:in|from|inside)\s+(?:my|the|this)\s+(?:current\s+|active\s+|present\s+)?"
    r"(?:project|workspace|repo|repository)\b",
    re.IGNORECASE,
)
_IN_VSCODE = re.compile(r"[\s,]*\b(?:in|with|using)\s+(?:vs\s*code|visual\s+studio\s+code|the\s+editor)\b", re.IGNORECASE)


@dataclass(frozen=True)
class FileRequest:
    query: Query
    current_file: bool = False
    spoken: str = ""
    anywhere: bool = False  # look beyond the current project from the start

    @property
    def wants_folder(self) -> bool:
        return self.query.want_folder


def _normalise(text: str) -> str:
    spoken = (text or "").strip()
    for pattern, replacement in _SPOKEN_PUNCTUATION:
        spoken = re.sub(pattern, replacement, spoken, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", spoken).strip()


def parse_file_request(text: str) -> FileRequest | None:
    """Return what to look for, or None when this is not a file or folder request."""
    spoken = _normalise(text)
    if not spoken:
        return None
    body = _LEAD_IN.sub("", spoken, count=1).rstrip(" .!?")
    if not body:
        return None

    anywhere = bool(_ANYWHERE.search(spoken))
    if anywhere:
        # "a PDF about billing somewhere on my system" - drop only the "where".
        body = _ANYWHERE.sub(" ", body).strip(" ,.") or body
    in_vscode = bool(_IN_VSCODE.search(body))
    body = _IN_VSCODE.sub("", body)
    scoped = bool(_THIS_PROJECT.search(body))
    body = _THIS_PROJECT.sub("", body).strip(" ,.")

    if _CURRENT_FILE.search(body) and not _FILENAME.search(body):
        return FileRequest(Query(), current_file=True, spoken=spoken)

    hint = ""
    found_hint = _FOLDER_HINT.search(body)
    if found_hint:
        hint = found_hint.group("hint").strip()
        body = (body[: found_hint.start()] + " " + body[found_hint.end():]).strip(" ,.")

    # A file type narrows the search but is not what to search for, so it is
    # read first and kept aside: "the Python file that records audio" is a
    # description of a .py file, not a request for a file called "python".
    extensions, body = _file_type(body)

    found_name = _FILENAME.search(body) or _NAMED.search(body) or _CALLED.search(body)
    if found_name:
        name = found_name.group("name").strip()
        return FileRequest(
            Query(filename=name, folder_hint=hint, extensions=extensions),
            spoken=spoken, anywhere=anywhere,
        )

    described = _DESCRIBED_FILE.search(body)
    if described:
        kind = described.group("kind").lower()
        wants_folder = kind in ("folder", "directory")
        description = described.group("description").strip(" ,.")
        if not description:
            return None
        if kind not in _GENERIC_KINDS:
            description = f"{kind} {description}"
        return FileRequest(
            Query(
                folder_hint=hint, description=description, want_folder=wants_folder,
                extensions=() if wants_folder else extensions,
            ),
            spoken=spoken, anywhere=anywhere,
        )

    # "a PDF about billing": the type is known, the subject is the description.
    topic = _TOPIC.search(body)
    if topic and extensions:
        subject = topic.group("topic").strip(" ,.")
        if subject and not _is_reserved(subject):
            return FileRequest(
                Query(folder_hint=hint, description=subject, extensions=extensions),
                spoken=spoken, anywhere=anywhere,
            )

    # "the parser file", "the tts script": a name with no extension spoken.
    bare = _BARE_NAME.search(body)
    if bare and not _is_reserved(bare.group("name")):
        return FileRequest(
            Query(filename=bare.group("name"), folder_hint=hint, extensions=extensions),
            spoken=spoken, anywhere=anywhere,
        )

    # "my billing PDF": whatever words are left are the name to look for.
    if extensions:
        words = [w for w in re.split(r"[\s,]+", body) if w and not _is_reserved(w)]
        if words:
            return FileRequest(
                Query(filename=" ".join(words), folder_hint=hint, extensions=extensions),
                spoken=spoken, anywhere=anywhere,
            )

    if (scoped or in_vscode) and body and not _is_reserved(body):
        if re.fullmatch(r"[\w][\w.\-]{1,40}", body.strip()):
            return FileRequest(Query(filename=body.strip(), folder_hint=hint), spoken=spoken)

    if hint and _WANTS_FOLDER.search(spoken) and not body:
        return FileRequest(Query(filename=hint, want_folder=True), spoken=spoken)
    return None


def _file_type(body: str) -> tuple[tuple[str, ...], str]:
    """Pull a file type out of the request, leaving the rest of the words alone.

    Words like "text" and "python" only count as a type when a noun follows
    them, so "text-to-speech" is not mistaken for a request for a .txt file.
    """
    for pattern, key in (
        (_STANDALONE_TYPE, "type"),
        (_QUALIFIED_TYPE, "type"),
    ):
        found = pattern.search(body)
        if found:
            extensions = _DOCUMENT_TYPES[found.group(key).lower()]
            rest = (body[: found.start()] + " " + body[found.end():]).strip(" ,.")
            return extensions, re.sub(r"\s+", " ", rest)
    return (), body
