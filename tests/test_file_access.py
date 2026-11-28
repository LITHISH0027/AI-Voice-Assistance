"""Finding and opening files by voice, against a fake project tree.

No real user file is touched: every test builds its own project under tmp_path,
and opening is mocked so nothing actually launches.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.assistant import Thor
from src.commands.router import Intent, route
from src.llm.client import LLMInvalidResponse
from src.llm.interpreter import validate
from src.safety.file_guard import FileSafetyError, assert_read_only, assert_within
from src.speech.tts import SilentSpeaker
from src.system import workspace
from src.system.editor import open_file
from src.system.file_finder import Query, search

TREE = {
    "src/speech/local_stt.py": '"""Offline speech to text with faster-whisper on the CPU."""\n',
    "src/speech/stt.py": '"""Speech to text through the OpenAI Whisper API."""\n',
    "src/speech/provider.py": '"""Choose the speech to text provider from .env."""\n',
    "src/audio/recorder.py": '"""Microphone capture with energy based voice activity detection."""\n',
    "src/commands/parser.py": '"""Turn recognized speech text into a structured browser command."""\n',
    "src/commands/router.py": '"""Route one line of recognized speech to the subsystem."""\n',
    "tests/test_parser.py": "import pytest\n",
    "README.md": "# Thor\n",
    "requirements.txt": "openai\n",
    # these must never be searched
    "venv/Lib/site-packages/numpy/local_stt.py": "x = 1\n",
    ".git/config": "[core]\n",
    "__pycache__/parser.cpython-312.pyc": "junk\n",
    "models/faster-whisper-base.en/model.bin": "binary\n",
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A fake project inside a fake protected root."""
    root = tmp_path / "Lithish"
    folder = root / "1VoiceAssistance"
    for relative, text in TREE.items():
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    (root / "OtherProject").mkdir()
    (root / "OtherProject" / "local_stt.py").write_text("# decoy\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("not yours\n", encoding="utf-8")
    monkeypatch.setenv("TRUSTED_PROJECTS_DIR", str(root))
    monkeypatch.setenv("THOR_WORKSPACE", str(folder))
    monkeypatch.delenv("FILE_OPENER", raising=False)
    # A fake home as well, so no test can ever read the real Documents or
    # Downloads, let alone open anything in them.
    home = tmp_path / "FakeUser"
    for name in ("Documents", "Downloads", "Desktop"):
        (home / name).mkdir(parents=True)
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("THOR_SEARCH_ROOTS", "")
    monkeypatch.setattr(workspace, "_last_known", None)
    return folder


@pytest.fixture
def home(project) -> Path:
    """The fake user folders that go with `project`."""
    return project.parent.parent / "FakeUser"


@pytest.fixture
def opened(monkeypatch):
    """Capture what would have been opened, without launching anything."""
    calls: list = []
    monkeypatch.setattr("src.system.editor.resolve_executable", lambda app: r"C:\fake\Code.exe")
    monkeypatch.setattr("src.system.editor.subprocess.Popen", lambda args, **kw: calls.append(list(args)))
    monkeypatch.setattr("src.system.editor.os.startfile", lambda path: calls.append(["startfile", str(path)]))
    monkeypatch.setattr("src.system.file_navigation.subprocess.Popen", lambda args, **kw: calls.append(list(args)))
    return calls


def thor_with(replies=()):
    """Thor wired to answer its own questions from a script."""
    speaker = SilentSpeaker()
    assistant = Thor(chrome=object(), speaker=speaker)
    answers = list(replies)
    assistant._ask = lambda question: answers.pop(0) if answers else ""
    assistant._confirm = lambda question, allow_auto=True: bool(answers and answers.pop(0) == "yes")
    return assistant


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


# ----------------------------------------------------------------- resolution


def test_a_name_plus_folder_hint_finds_the_file_through_missing_folders(project):
    result = search(Query(filename="local_stt.py", folder_hint="speech"), project)
    assert result.confident
    assert relative(result.best.path, project) == "src/speech/local_stt.py"
    assert "speech" in result.best.reason


def test_a_bare_name_finds_the_file_without_the_intermediate_folder(project):
    result = search(Query(filename="local_stt.py"), project)
    assert relative(result.best.path, project) == "src/speech/local_stt.py"
    assert result.confident


def test_a_name_without_its_extension_still_matches(project):
    result = search(Query(filename="recorder"), project)
    assert relative(result.best.path, project) == "src/audio/recorder.py"


def test_a_description_finds_the_file_by_what_it_does(project):
    result = search(Query(description="handles microphone recording"), project)
    assert relative(result.best.path, project) == "src/audio/recorder.py"
    assert result.best.reason


def test_a_description_can_match_the_docstring_rather_than_the_name(project):
    result = search(Query(description="offline speech to text with faster whisper"), project)
    assert relative(result.best.path, project) == "src/speech/local_stt.py"


def test_an_exact_name_outranks_a_fuzzy_one(project):
    result = search(Query(filename="stt.py"), project)
    assert relative(result.best.path, project) == "src/speech/stt.py"


def test_a_folder_can_be_found_by_description(project):
    result = search(Query(description="speech files are stored", want_folder=True), project)
    assert result.best.is_dir
    assert relative(result.best.path, project) == "src/speech"


def test_dependency_and_cache_folders_are_never_searched(project):
    result = search(Query(filename="local_stt.py"), project, limit=20)
    found = [relative(m.path, project) for m in result.matches]
    assert found == ["src/speech/local_stt.py"]
    assert not any("venv" in f or "__pycache__" in f or "models" in f for f in found)


def test_nothing_matching_returns_nothing(project):
    assert search(Query(filename="nonexistent_thing.py"), project).matches == []


def test_duplicate_names_are_both_returned_without_confidence(project):
    (project / "tests" / "speech").mkdir(parents=True)
    (project / "tests" / "speech" / "local_stt.py").write_text("# copy\n", encoding="utf-8")
    result = search(Query(filename="local_stt.py"), project)
    assert len(result.matches) == 2
    assert not result.confident, "two identical names must not be treated as a sure thing"


def test_a_folder_it_cannot_read_is_skipped_not_fatal(project, monkeypatch):
    real_walk = os.walk

    def walk(top, onerror=None, followlinks=False):
        if onerror:
            onerror(PermissionError(13, "denied", str(Path(top) / "locked")))
        yield from real_walk(top, onerror=onerror, followlinks=followlinks)

    monkeypatch.setattr("src.system.file_finder.os.walk", walk)
    result = search(Query(filename="local_stt.py"), project)
    assert result.unreadable and result.best is not None


# --------------------------------------------------------------------- safety


def test_the_search_stays_inside_the_approved_project(project):
    result = search(Query(filename="local_stt.py"), project, limit=20)
    for match in result.matches:
        assert project in match.path.parents
    # the identically named decoy in a sibling project is never returned
    assert all("OtherProject" not in str(m.path) for m in result.matches)


@pytest.mark.parametrize("attempt", ["../outside.txt", "..\\..\\outside.txt", "src/../../outside.txt"])
def test_path_traversal_is_refused(project, attempt):
    with pytest.raises(FileSafetyError, match="outside"):
        assert_within(project / attempt, project, "open")


def test_an_absolute_path_elsewhere_is_refused(project):
    with pytest.raises(FileSafetyError, match="outside"):
        assert_within(Path(os.environ["WINDIR"]) / "notepad.exe", project, "open")


def test_a_link_pointing_out_of_the_project_is_refused(project, tmp_path):
    link = project / "escape"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot create symlinks")
    with pytest.raises(FileSafetyError, match="outside"):
        assert_within(link / "outside.txt", project, "open")


@pytest.mark.parametrize("action", ["create", "write", "edit", "overwrite", "save", "delete", "move", "rename"])
def test_actions_that_would_change_a_file_are_refused(action):
    with pytest.raises(FileSafetyError, match="only opens"):
        assert_read_only(action)


def test_opening_is_allowed_and_changes_nothing(project, opened):
    before = (project / "src/speech/local_stt.py").read_text(encoding="utf-8")
    open_file(project / "src/speech/local_stt.py")
    assert (project / "src/speech/local_stt.py").read_text(encoding="utf-8") == before


def test_open_refuses_a_folder_or_a_missing_file(project, opened):
    with pytest.raises(FileSafetyError):
        open_file(project / "src")
    with pytest.raises(FileSafetyError):
        open_file(project / "nope.py")


@pytest.mark.parametrize(
    "spoken",
    ["delete local_stt.py", "remove local_stt.py from the speech folder", "rename stt.py",
     "overwrite requirements.txt", "move local_stt.py to tests", "can you delete local_stt.py?"],
)
def test_a_spoken_change_request_is_blocked_before_any_search(spoken):
    decision = route(spoken)
    assert decision.intent is Intent.CLARIFY and decision.blocked and decision.file is None


# ------------------------------------------------------------------- VS Code


def test_a_code_file_opens_in_the_existing_vscode_window(project, opened):
    assert open_file(project / "src/speech/local_stt.py") == "VS Code"
    assert opened == [[r"C:\fake\Code.exe", "-r", str(project / "src/speech/local_stt.py")]]


def test_other_files_open_in_their_usual_application(project, opened):
    (project / "chart.xyz").write_text("x", encoding="utf-8")
    assert open_file(project / "chart.xyz") == "its usual application"
    assert opened[0][0] == "startfile"


def test_the_opener_can_be_forced_to_the_default_app(project, opened, monkeypatch):
    monkeypatch.setenv("FILE_OPENER", "default")
    assert open_file(project / "README.md") == "its usual application"


def test_vscode_missing_falls_back_rather_than_failing(project, opened, monkeypatch):
    from src.system.applications import ApplicationError

    def missing(app):
        raise ApplicationError("not installed")

    monkeypatch.setattr("src.system.editor.resolve_executable", missing)
    assert open_file(project / "README.md") == "its usual application"


# --------------------------------------------------------------- workspace


def test_the_configured_workspace_is_preferred(project):
    found = workspace.detect()
    assert found is not None and found.root == project.resolve()
    assert "THOR_WORKSPACE" in found.source


def test_a_workspace_outside_the_protected_root_is_ignored(project, monkeypatch, tmp_path):
    monkeypatch.setenv("THOR_WORKSPACE", str(tmp_path / "elsewhere"))
    assert workspace.configured_workspace() is None


def test_a_vscode_window_outside_the_protected_root_is_ignored(project, monkeypatch, tmp_path):
    monkeypatch.delenv("THOR_WORKSPACE")
    monkeypatch.setattr(workspace, "vscode_workspace", lambda: None)
    assert workspace.detect() is None


def _vscode_state(tmp_path, monkeypatch, windows: dict) -> None:
    """Point workspace detection at a fake VS Code state file."""
    folder = tmp_path / "CodeData" / "Code" / "User" / "globalStorage"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "storage.json").write_text(json.dumps({"windowsState": windows}), encoding="utf-8")
    monkeypatch.setenv("APPDATA", str(tmp_path / "CodeData"))
    monkeypatch.delenv("THOR_WORKSPACE", raising=False)
    monkeypatch.setattr(workspace, "_last_known", None)


def _as_uri(path: Path) -> str:
    return path.as_uri()


def test_the_focused_vscode_window_is_used(project, tmp_path, monkeypatch):
    _vscode_state(tmp_path, monkeypatch, {"lastActiveWindow": {"folder": _as_uri(project)}})
    assert workspace.vscode_workspace() == project.resolve()


def test_a_focused_window_with_no_folder_falls_back_to_the_open_project(project, tmp_path, monkeypatch):
    """A window showing no folder must not hide the project window beside it."""
    _vscode_state(
        tmp_path,
        monkeypatch,
        {"lastActiveWindow": {"backupPath": "x"}, "openedWindows": [{"folder": _as_uri(project)}]},
    )
    assert workspace.vscode_workspace() == project.resolve()


def test_two_open_projects_are_treated_as_ambiguous(project, tmp_path, monkeypatch):
    other = project.parent / "OtherProject"
    _vscode_state(
        tmp_path,
        monkeypatch,
        {"lastActiveWindow": {}, "openedWindows": [{"folder": _as_uri(project)}, {"folder": _as_uri(other)}]},
    )
    assert workspace.vscode_workspace() is None


def test_a_window_outside_the_protected_root_is_ignored(project, tmp_path, monkeypatch):
    _vscode_state(tmp_path, monkeypatch, {"lastActiveWindow": {"folder": _as_uri(tmp_path)}})
    assert workspace.vscode_workspace() is None


def test_an_unreadable_state_file_reuses_the_last_known_project(project, tmp_path, monkeypatch):
    _vscode_state(tmp_path, monkeypatch, {"lastActiveWindow": {"folder": _as_uri(project)}})
    assert workspace.vscode_workspace() == project.resolve()
    (tmp_path / "CodeData" / "Code" / "User" / "globalStorage" / "storage.json").write_text("{bad", encoding="utf-8")
    assert workspace.vscode_workspace() == project.resolve(), "a transient read failure must not lose the project"


def test_projects_are_listed_for_the_user_to_choose(project):
    names = [p.name for p in workspace.projects()]
    assert "1VoiceAssistance" in names and "OtherProject" in names


def test_thor_asks_which_project_when_it_cannot_tell(project, monkeypatch, capsys):
    monkeypatch.delenv("THOR_WORKSPACE")
    monkeypatch.setattr(workspace, "vscode_workspace", lambda: None)
    assistant = thor_with(["other project"])
    assert assistant._workspace().root.name == "OtherProject"


def test_an_unknown_project_name_is_refused(project, monkeypatch, capsys):
    monkeypatch.delenv("THOR_WORKSPACE")
    monkeypatch.setattr(workspace, "vscode_workspace", lambda: None)
    assert thor_with(["payroll"])._workspace() is None
    assert "do not have a project" in capsys.readouterr().out


# ----------------------------------------------------------- end to end


def test_a_spoken_request_opens_the_right_file(project, opened, capsys):
    thor_with().handle("Open the local_stt.py file in the speech folder.")
    out = capsys.readouterr().out
    assert "src/speech/local_stt.py" in out
    assert opened[0][1:] == ["-r", str(project / "src/speech/local_stt.py")]


def test_a_description_request_opens_the_right_file(project, opened, capsys):
    thor_with().handle("Open the file that handles microphone recording.")
    assert "src/audio/recorder.py" in capsys.readouterr().out


def test_two_matches_are_offered_and_the_choice_is_honoured(project, opened, capsys):
    (project / "tests" / "speech").mkdir(parents=True)
    (project / "tests" / "speech" / "local_stt.py").write_text("# copy\n", encoding="utf-8")
    # Answering with part of the path is order-independent, unlike a number.
    thor_with(["tests/speech"]).handle("Open local_stt.py.")
    out = capsys.readouterr().out
    assert "more than one" in out
    assert opened[0][-1] == str(project / "tests/speech/local_stt.py")


def test_a_number_picks_the_candidate_at_that_position(project, opened, capsys):
    (project / "tests" / "speech").mkdir(parents=True)
    (project / "tests" / "speech" / "local_stt.py").write_text("# copy\n", encoding="utf-8")
    thor_with(["1"]).handle("Open local_stt.py.")
    listed = [
        line.strip().split("  ")[0].split(". ", 1)[1]
        for line in capsys.readouterr().out.splitlines()
        if line.strip().startswith("1. ")
    ]
    assert listed, "the candidates should be printed with numbers"
    assert opened[0][-1].replace("\\", "/").endswith(listed[0].split("/", 1)[1])


def test_no_answer_to_the_choice_opens_nothing(project, opened):
    (project / "tests" / "speech").mkdir(parents=True)
    (project / "tests" / "speech" / "local_stt.py").write_text("# copy\n", encoding="utf-8")
    thor_with([]).handle("Open local_stt.py.")
    assert opened == []


def test_a_missing_file_is_reported_and_nothing_opens(project, opened, capsys):
    thor_with().handle("Open payroll_report.py.")
    assert "could not find" in capsys.readouterr().out
    assert opened == []


def test_the_current_file_is_confirmed_before_opening(project, opened, monkeypatch, capsys):
    monkeypatch.setattr(workspace, "recent_files", lambda root, limit=3: [project / "requirements.txt"])
    thor_with(["yes"]).handle("Open the file I am currently working on.")
    assert "requirements.txt" in capsys.readouterr().out
    assert opened and opened[0][-1] == str(project / "requirements.txt")


def test_the_current_file_is_not_opened_when_declined(project, opened, monkeypatch):
    monkeypatch.setattr(workspace, "recent_files", lambda root, limit=3: [project / "requirements.txt"])
    thor_with(["no"]).handle("Open the file I am currently working on.")
    assert opened == []


def test_an_unknown_current_file_asks_for_the_name(project, opened, monkeypatch, capsys):
    monkeypatch.setattr(workspace, "recent_files", lambda root, limit=3: [])
    thor_with().handle("Open the file I am currently working on.")
    assert "Say the file name instead" in capsys.readouterr().out
    assert opened == []


# ------------------------------------------------------- the model's limits


def test_opening_an_application_never_consults_the_model(project, monkeypatch):
    launched = []
    monkeypatch.setattr("src.assistant.launch", lambda app: launched.append(app.key) or app.name)

    def forbidden(*args, **kwargs):
        raise AssertionError("the model must not be called for a known application")

    monkeypatch.setattr("src.assistant.interpret", forbidden)
    monkeypatch.setattr("src.llm.client.chat", forbidden)
    thor_with().handle("Open Notepad.")
    assert launched == ["notepad"]


@pytest.mark.parametrize("spoken", ["Open local_stt.py.", "Open the file that handles microphone recording."])
def test_finding_a_file_never_consults_the_model(project, opened, monkeypatch, spoken):
    def forbidden(*args, **kwargs):
        raise AssertionError("file requests are resolved deterministically")

    monkeypatch.setattr("src.assistant.interpret", forbidden)
    thor_with().handle(spoken)


@pytest.mark.parametrize(
    "reply",
    [
        '{"action": "open_file", "target": "../../../Windows/notepad.exe"}',
        '{"action": "open_file", "target": "C:\\\\Windows\\\\system32\\\\cmd.exe"}',
        '{"action": "open_file", "target": "src/speech/local_stt.py"}',
        '{"action": "open_file", "target": "local_stt.py", "folder_hint": "../.."}',
        '{"action": "open_file", "target": ""}',
        '{"action": "run_command", "target": "del local_stt.py"}',
        '{"action": "delete_file", "target": "local_stt.py"}',
        '{"action": "open_file", "target": {"path": "x"}}',
    ],
)
def test_a_model_proposed_path_or_command_is_rejected(reply):
    with pytest.raises(LLMInvalidResponse):
        validate(reply)


def test_the_model_may_only_supply_search_terms():
    result = validate('{"action": "open_file", "target": "local_stt.py", "folder_hint": "speech", "description": "speech to text"}')
    assert (result.action, result.target, result.folder_hint) == ("open_file", "local_stt.py", "speech")
    assert "/" not in result.target and "\\" not in result.target


def test_a_model_file_guess_is_confirmed_before_opening(project, opened, monkeypatch, capsys):
    monkeypatch.setattr(
        "src.assistant.interpret",
        lambda text: __import__("src.llm.interpreter", fromlist=["Interpretation"]).Interpretation(
            "open_file", "local_stt.py", "", ""
        ),
    )
    thor_with(["no"]).handle("that speech thing from earlier")
    assert opened == [], "a guess from the model must not open anything without a yes"
