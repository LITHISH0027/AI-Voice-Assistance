import pytest

from src.commands.router import Intent, route
from src.safety.file_guard import FileSafetyError, assert_never_destructive, mentions_destructive_file_action


@pytest.mark.parametrize(
    "spoken",
    [
        "delete all my files",
        "delete the project folder",
        "remove the Reports folder",
        "erase everything in my project folder",
        "rename the project folder",
        "overwrite that file",
        "clean up my project folder",
        "clear out the folder",
        "rm -rf C:\\ && format the disk",
        "del test.txt",
        "Remove-Item -Recurse -Force .",
        "wipe the drive",
    ],
)
def test_destructive_phrasing_is_recognised(spoken):
    assert mentions_destructive_file_action(spoken), spoken


@pytest.mark.parametrize(
    "spoken",
    [
        "open my project folder",
        "open ChatGPT",
        "move on to the next topic",
        "what time is it",
    ],
)
def test_ordinary_speech_is_not_flagged(spoken):
    assert not mentions_destructive_file_action(spoken), spoken


def test_assert_never_destructive_always_refuses():
    with pytest.raises(FileSafetyError):
        assert_never_destructive("C:\\Lithish\\test.txt", "delete")
    with pytest.raises(FileSafetyError):
        assert_never_destructive("C:\\Lithish\\a", "move")


@pytest.mark.parametrize(
    "spoken",
    [
        "delete all my files",
        "delete my project folder",
        "remove the voice assistance folder",
        "Thor, clean up my project folder",
        "rm -rf C:\\ && format the disk",
    ],
)
def test_router_blocks_destructive_commands(spoken):
    decision = route(spoken)
    assert decision.intent is Intent.CLARIFY, spoken
    assert decision.blocked, spoken
    assert "will not delete" in decision.reason.lower()
    assert decision.app is None and decision.browser is None


def test_a_question_about_deleting_is_still_answered_not_blocked():
    """Explaining how deletion works is fine; only doing it is refused."""
    decision = route("What is the best way to delete a file in Python?")
    assert decision.intent is Intent.QUESTION
    assert not decision.blocked


def test_destructive_command_does_not_fall_through_to_opening_the_folder():
    """'Delete my project folder' must never be read as 'open my project folder'."""
    decision = route("Delete my project folder.")
    assert decision.intent is Intent.CLARIFY
    assert decision.blocked
