"""Searching beyond the active project: documents, limits, and scope escalation.

Every root is a folder built under tmp_path, including a fake home, so no real
Documents or Downloads folder is ever read and nothing is ever opened.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pytest

from src.assistant import Thor
from src.commands.file_request import parse_file_request
from src.commands.router import Intent, route
from src.llm import interpreter
from src.safety.file_guard import FileSafetyError
from src.speech.tts import SilentSpeaker
from src.system import search_roots, workspace
from src.system.file_finder import DEFAULT_BUDGET_S, Query, search, search_roots as search_in_roots


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A project, a fake home with documents, and nothing else reachable."""
    root = tmp_path / "Lithish"
    project = root / "1VoiceAssistance"
    (project / "src" / "speech").mkdir(parents=True)
    (project / "src" / "speech" / "tts.py").write_text(
        '"""Text to speech over Windows SAPI, from a worker thread."""\n', encoding="utf-8"
    )
    (project / "src" / "speech" / "local_stt.py").write_text(
        '"""Offline speech to text with faster-whisper."""\n', encoding="utf-8"
    )
    (project / "src" / "audio").mkdir(parents=True)
    (project / "src" / "audio" / "recorder.py").write_text(
        '"""Microphone capture with voice activity detection."""\n', encoding="utf-8"
    )

    home = tmp_path / "FakeUser"
    documents, downloads, desktop = home / "Documents", home / "Downloads", home / "Desktop"
    for folder in (documents, downloads, desktop):
        folder.mkdir(parents=True)
    (documents / "billing.pdf").write_bytes(b"%PDF-1.4\n/Title (Billing summary 2026)\n")
    (downloads / "holiday photos.txt").write_text("beach\n", encoding="utf-8")
    (desktop / "notes.txt").write_text("remember the milk\n", encoding="utf-8")

    monkeypatch.setenv("TRUSTED_PROJECTS_DIR", str(root))
    monkeypatch.setenv("THOR_WORKSPACE", str(project))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("THOR_SEARCH_ROOTS", "")
    monkeypatch.delenv("FILE_OPENER", raising=False)
    monkeypatch.setattr(workspace, "_last_known", None)
    return {"root": root, "project": project, "home": home, "documents": documents, "downloads": downloads}


@pytest.fixture
def opened(monkeypatch):
    calls: list = []
    monkeypatch.setattr("src.system.editor.resolve_executable", lambda app: r"C:\fake\Code.exe")
    monkeypatch.setattr("src.system.editor.subprocess.Popen", lambda args, **kw: calls.append(list(args)))
    monkeypatch.setattr("src.system.editor.os.startfile", lambda path: calls.append(["startfile", str(path)]))
    monkeypatch.setattr("src.system.file_navigation.subprocess.Popen", lambda args, **kw: calls.append(list(args)))
    return calls


@pytest.fixture
def no_llm(monkeypatch):
    """Fail loudly if anything reaches the model."""
    def forbidden(*args, **kwargs):
        raise AssertionError("no model call was expected here")

    monkeypatch.setattr("src.assistant.interpret", forbidden)
    monkeypatch.setattr("src.assistant.rank_candidates", forbidden)
    monkeypatch.setattr("src.llm.client.chat", forbidden)


def thor(replies=()):
    answers = list(replies)
    assistant = Thor(chrome=object(), speaker=SilentSpeaker())
    assistant._ask = lambda question: answers.pop(0) if answers else ""
    assistant._confirm = lambda question, allow_auto=True: bool(answers and answers.pop(0) == "yes")
    return assistant


# -------------------------------------------------------- exact name, no folder


def test_tts_py_is_found_without_naming_its_folder(world, opened, no_llm, capsys):
    thor().handle("Open tts.py.")
    assert opened and opened[0][-1] == str(world["project"] / "src/speech/tts.py")
    assert "src/speech/tts.py" in capsys.readouterr().out.replace("\\", "/")


@pytest.mark.parametrize("spoken", ["Open the TTS file.", "Open the tts module."])
def test_a_name_without_an_extension_is_found(world, opened, no_llm, spoken):
    thor().handle(spoken)
    assert opened and opened[0][-1].endswith("tts.py")


def test_an_exact_name_request_never_calls_the_model(world, opened, no_llm):
    thor().handle("Open local_stt.py.")  # no_llm would raise if it did
    assert opened


# --------------------------------------------------------------- descriptions


def test_a_description_finds_the_file(world, opened, no_llm):
    thor().handle("Open the file that handles text to speech.")
    assert opened and opened[0][-1].endswith("tts.py")


def test_a_python_file_type_narrows_a_description(world, opened, no_llm):
    request = parse_file_request("Find the Python file that records microphone audio.")
    assert request.query.extensions == (".py",)
    assert request.query.description
    thor().handle("Find the Python file that records microphone audio.")
    assert opened and opened[0][-1].endswith("recorder.py")


# ------------------------------------------------------- outside the workspace


def test_a_pdf_in_documents_is_found_outside_the_project(world, opened, no_llm, capsys):
    thor().handle("I have a PDF about billing called billing.pdf somewhere in my system. Find and open it.")
    assert opened and opened[0] == ["startfile", str(world["documents"] / "billing.pdf")]
    out = capsys.readouterr().out
    assert "documents" in out.lower()


def test_a_document_found_by_type_and_name(world, opened, no_llm):
    thor().handle("Open my billing PDF.")
    assert opened and opened[0][-1].endswith("billing.pdf")


def test_a_pdf_found_by_its_title_rather_than_its_name(world, opened, no_llm):
    renamed = world["documents"] / "scan0012.pdf"
    (world["documents"] / "billing.pdf").rename(renamed)
    thor().handle("Find the PDF about billing.")
    assert opened and opened[0][-1] == str(renamed)


def test_a_word_document_is_matched_on_its_text(world, opened, no_llm):
    path = world["documents"] / "untitled1.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("docProps/core.xml", "<cp><dc:title>Quarterly invoice</dc:title></cp>")
        archive.writestr("word/document.xml", "<w:p><w:t>invoice for plumbing work</w:t></w:p>")
    thor().handle("Find the Word document about plumbing.")
    assert opened and opened[0][-1] == str(path)


def test_the_project_is_searched_before_the_home_folders(world, opened, no_llm, capsys):
    """A name that exists in both places resolves to the project copy."""
    (world["documents"] / "tts.py").write_text("# decoy\n", encoding="utf-8")
    thor().handle("Open tts.py.")
    assert opened[0][-1] == str(world["project"] / "src/speech/tts.py")


def test_several_matching_pdfs_are_offered_for_selection(world, opened, no_llm, capsys):
    for name in ("billing march.pdf", "billing april.pdf"):
        (world["downloads"] / name).write_bytes(b"%PDF-1.4\n")
    thor(["billing april"]).handle("Open my billing PDF.")
    out = capsys.readouterr().out
    assert "more than one" in out
    assert opened and opened[0][-1].endswith("billing april.pdf")


def test_nothing_found_is_said_plainly_and_opens_nothing(world, opened, no_llm, capsys):
    thor().handle("Open payroll_report_2019.pdf.")
    out = capsys.readouterr().out
    assert "could not find" in out
    assert opened == []


def test_after_nothing_is_found_a_named_folder_can_be_searched(world, opened, no_llm, tmp_path, capsys):
    extra = world["home"] / "Documents" / "archive"
    extra.mkdir()
    (extra / "payroll_report_2019.pdf").write_bytes(b"%PDF-1.4\n")
    thor([str(extra)]).handle("Open payroll_report_2019.pdf.")
    assert opened and opened[0][-1].endswith("payroll_report_2019.pdf")


def test_a_folder_outside_the_approved_roots_is_refused(world, opened, no_llm, tmp_path, capsys):
    outside = tmp_path / "Elsewhere"
    outside.mkdir()
    (outside / "payroll_report_2019.pdf").write_bytes(b"%PDF-1.4\n")
    thor([str(outside)]).handle("Open payroll_report_2019.pdf.")
    assert opened == []
    assert "outside the folders I may use" in capsys.readouterr().out


# ------------------------------------------------------------ limits and safety


def test_system_folders_are_never_search_roots(world, monkeypatch):
    monkeypatch.setenv("THOR_SEARCH_ROOTS", os.getenv("SystemRoot", r"C:\Windows"))
    for root in search_roots.approved_roots():
        assert not search_roots.is_system_path(root.path)


def test_opening_a_windows_file_is_refused(world):
    system = Path(os.getenv("SystemRoot", r"C:\Windows"))
    with pytest.raises(FileSafetyError, match="belongs to Windows"):
        search_roots.assert_openable(system / "notepad.exe")


def test_a_system_folder_inside_a_root_is_not_descended_into(world):
    buried = world["documents"] / "AppData" / "secret.txt"
    buried.parent.mkdir()
    buried.write_text("x", encoding="utf-8")
    with pytest.raises(FileSafetyError, match="AppData"):
        search_roots.assert_openable(buried)
    found = search(Query(filename="secret.txt"), world["documents"])
    assert found.matches == [], "AppData must not be searched"


@pytest.mark.parametrize("excluded", ["venv", "node_modules", "__pycache__", ".git", "models"])
def test_dependency_folders_are_excluded(world, excluded):
    hidden = world["project"] / excluded / "needle.py"
    hidden.parent.mkdir(parents=True)
    hidden.write_text("x", encoding="utf-8")
    assert search(Query(filename="needle.py"), world["project"]).matches == []


def test_the_search_stops_when_its_time_runs_out(world):
    deep = world["downloads"]
    for index in range(40):
        deep = deep / f"level{index}"
        deep.mkdir()
        (deep / f"file{index}.txt").write_text("x", encoding="utf-8")
    result = search(Query(filename="file39.txt"), world["downloads"], budget_s=0.0)
    assert result.stopped_early


def test_the_search_can_be_cancelled(world):
    result = search(Query(filename="tts.py"), world["project"], should_stop=lambda: True)
    assert result.stopped_early and result.matches == []


def test_a_permission_error_is_reported_not_raised(world, monkeypatch):
    real_walk = os.walk

    def walk(top, onerror=None, followlinks=False):
        if onerror:
            onerror(PermissionError(13, "denied", str(Path(top) / "locked")))
        yield from real_walk(top, onerror=onerror, followlinks=followlinks)

    monkeypatch.setattr("src.system.file_finder.os.walk", walk)
    result = search(Query(filename="tts.py"), world["project"])
    assert result.unreadable and result.best is not None


@pytest.mark.parametrize("attempt", ["../../outside.txt", "..\\..\\..\\Windows\\notepad.exe"])
def test_traversal_out_of_every_root_is_refused(world, attempt):
    with pytest.raises(FileSafetyError):
        search_roots.assert_openable(world["project"] / attempt)


def test_a_link_out_of_the_roots_is_refused(world, tmp_path):
    link = world["project"] / "escape"
    try:
        link.symlink_to(tmp_path / "Elsewhere", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot create symlinks")
    (tmp_path / "Elsewhere").mkdir(exist_ok=True)
    (tmp_path / "Elsewhere" / "x.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileSafetyError):
        search_roots.assert_openable(link / "x.txt")


def test_searching_and_opening_change_nothing(world, opened, no_llm):
    before = {p: p.read_bytes() for p in world["project"].rglob("*") if p.is_file()}
    thor().handle("Open tts.py.")
    thor().handle("Open the file that handles text to speech.")
    after = {p: p.read_bytes() for p in world["project"].rglob("*") if p.is_file()}
    assert before == after


@pytest.mark.parametrize("spoken", ["delete tts.py", "overwrite billing.pdf", "move tts.py to Documents"])
def test_change_requests_are_still_blocked(world, opened, spoken):
    decision = route(spoken)
    assert decision.blocked and decision.intent is Intent.CLARIFY
    assert opened == []


# ----------------------------------------------------------- the model's role


def test_ranking_only_ever_returns_a_listed_position(monkeypatch):
    labels = ["a.pdf", "b.pdf", "c.pdf"]
    for reply, expected in (('{"choice": 2}', 1), ('{"choice": 0}', None), ('{"choice": 9}', None),
                            ('{"choice": "b.pdf"}', None), ('{"choice": true}', None), ("not json", None)):
        monkeypatch.setattr("src.llm.interpreter.chat", lambda *a, **k: reply)
        assert interpreter.rank_candidates("billing", labels) == expected


def test_ranking_survives_the_model_being_unavailable(monkeypatch):
    from src.llm.client import LLMUnavailable

    def down(*args, **kwargs):
        raise LLMUnavailable("not running")

    monkeypatch.setattr("src.llm.interpreter.chat", down)
    assert interpreter.rank_candidates("billing", ["a.pdf"]) is None


def test_a_model_chosen_candidate_still_needs_approval_and_is_validated(world, opened, monkeypatch):
    for name in ("billing march.pdf", "billing april.pdf"):
        (world["downloads"] / name).write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr("src.assistant.rank_candidates", lambda description, labels: 0)
    thor(["no"]).handle("Find the PDF about billing.")
    assert opened == [], "a ranked suggestion must still be confirmed"


def test_the_model_cannot_introduce_a_path_of_its_own(world, opened, monkeypatch):
    """Ranking is by position in Thor's own shortlist, so a path cannot be injected."""
    monkeypatch.setattr("src.assistant.rank_candidates", lambda description, labels: 99)
    thor([]).handle("Find the PDF about billing.")
    assert opened == []
