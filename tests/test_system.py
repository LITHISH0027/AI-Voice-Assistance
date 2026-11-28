import pytest

from src.system.applications import find_app, resolve_executable
from src.system.file_navigation import (
    FileNavigationError,
    assert_inside_trusted_root,
    looks_like_folder_request,
    resolve_folder,
    trusted_root,
)


def test_known_apps_resolve():
    for spoken, key in {
        "Open VS Code.": "vscode",
        "open visual studio code": "vscode",
        "open notepad": "notepad",
        "open the calculator": "calculator",
    }.items():
        matched = find_app(spoken)
        assert len(matched) == 1, spoken
        assert matched[0].key == key, spoken


def test_unknown_app_matches_nothing():
    assert find_app("open photoshop") == ()


def test_notepad_executable_is_found_on_this_machine():
    app = find_app("notepad")[0]
    assert resolve_executable(app).lower().endswith("notepad.exe")


@pytest.fixture
def trusted(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    (root / "VoiceAssistance").mkdir(parents=True)
    (root / "Reports").mkdir()
    monkeypatch.setenv("TRUSTED_PROJECTS_DIR", str(root))
    return root


def test_folder_phrases_are_recognised():
    for spoken in ("Open my project folder.", "open the reports folder", "open my projects directory"):
        assert looks_like_folder_request(spoken), spoken
    assert not looks_like_folder_request("open chatgpt")


def test_project_folder_resolves_to_the_trusted_root(trusted):
    assert resolve_folder("Open my project folder.") == trusted.resolve()


def test_named_subfolder_resolves(trusted):
    assert resolve_folder("open the voice assistance folder") == (trusted / "VoiceAssistance").resolve()
    assert resolve_folder("open the reports folder") == (trusted / "Reports").resolve()


def test_unknown_subfolder_is_refused(trusted):
    with pytest.raises(FileNavigationError):
        resolve_folder("open the payroll folder")


def test_paths_outside_the_trusted_root_are_refused(trusted, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    for candidate in (outside, trusted.parent, trusted / ".." / "elsewhere"):
        with pytest.raises(FileNavigationError):
            assert_inside_trusted_root(candidate)


def test_trusted_paths_are_accepted(trusted):
    assert assert_inside_trusted_root(trusted / "Reports") == (trusted / "Reports").resolve()


def test_missing_configuration_refuses_everything(monkeypatch):
    monkeypatch.setenv("TRUSTED_PROJECTS_DIR", "")
    with pytest.raises(FileNavigationError):
        trusted_root()
