"""Thor: the continuous voice assistant loop.

Voice input and typed input go through the same `handle()` method, so the
browser and application behaviour is identical either way. Speech output runs on
its own thread, and Thor only reopens the microphone once it has stopped talking,
so it never transcribes its own voice as a new command.

`run()` accepts both at once: a voice-producer thread owns the microphone and a
text-producer thread reads stdin, and both feed a single queue so one typed or
spoken command is handled at a time without either input blocking the other.
"""

from __future__ import annotations

import os
import queue
import re
import threading
from pathlib import Path
import time

from src.audio.recorder import MicrophoneError, Recorder, available_microphones
from src.browser.chrome_controller import BrowserError, ChromeController
from src.commands.answering import AnswerError, answer
from src.browser.websites import SITES_BY_KEY
from src.commands.file_request import FileRequest, parse_file_request
from src.commands.parser import Action, BrowserCommand
from src.commands.router import Intent, is_yes, route
from src.diagnostics import log_stage
from src.llm.client import LLMInvalidResponse, LLMUnavailable
from src.llm.interpreter import contains_secret, interpret, rank_candidates
from src.speech.request_gate import TranscriptionGate
from src.speech import provider
from src.speech.provider import transcribe
from src.speech.stt import TranscriptionError
from src.speech.tts import SilentSpeaker, build_speaker
from src.system.applications import APPS_BY_KEY, ApplicationError, launch
from src.system import workspace
from src.system.editor import open_file
from src.system.file_finder import Query, search, search_roots
from src.system.search_roots import Root, approved_roots, assert_openable
from src.safety.file_guard import FileSafetyError, assert_within
from src.system.file_navigation import (
    FileNavigationError,
    open_folder,
    open_folder_anywhere,
    resolve_folder,
)
from src.safety.validator import SafetyError, confirm

GREETING = "Hi, I'm Thor. How can I help you?"

# Let the speakers fall quiet before reopening the microphone.
ECHO_TAIL_S = 0.35
IDLE_LISTEN_S = 15.0


def flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class Thor:
    def __init__(self, chrome=None, speaker=None, recorder=None, voice: bool = False):
        self.chrome = chrome if chrome is not None else ChromeController(headless=flag("HEADLESS"))
        self.speaker = speaker if speaker is not None else SilentSpeaker()
        self.recorder = recorder
        self.voice = voice
        self._mic_lock = threading.Lock()
        self._stop_watching = threading.Event()
        self._stop_run = threading.Event()
        self._inbox: queue.Queue[str] = queue.Queue()
        self._dual_mode = False
        self._gate = TranscriptionGate()
        self._utterances = 0  # how many things Thor has said, to spot self-capture

    # ------------------------------------------------------------------ output

    def say(self, text: str) -> None:
        print(f"Thor: {text}")
        self._utterances += 1
        self.speaker.say(text)

    def report(self, text: str) -> None:
        print(f"! {text}")
        self._utterances += 1
        self.speaker.say(text)

    # ----------------------------------------------------------------- command

    def handle(self, spoken: str) -> bool:
        """Act on one command. Returns False when Thor should stop listening."""
        decision = route(spoken, refine_prompts=flag("REFINE_PROMPTS", True))

        if decision.intent is Intent.SLEEP:
            self.say("Goodbye.")
            return False

        try:
            if decision.intent is Intent.CLARIFY:
                # Refusals, ambiguities and empty input are settled; only a
                # request the router could not understand goes to the model.
                if decision.blocked or decision.settled or decision.sites or decision.apps or not decision.text:
                    self.say(decision.reason)
                else:
                    self._interpret(decision)
            elif decision.intent is Intent.BROWSER:
                self._do_browser(decision.browser)
            elif decision.intent is Intent.APP:
                self._do_app(decision.app)
            elif decision.intent is Intent.FILE:
                self._do_file(decision.file)
            elif decision.intent is Intent.FOLDER:
                self._do_folder(decision.text)
            elif decision.intent is Intent.QUESTION:
                self._do_answer(decision.text)
        except (
            BrowserError,
            FileSafetyError,
            SafetyError,
            ApplicationError,
            FileNavigationError,
            AnswerError,
        ) as exc:
            self.report(str(exc))
        return True

    def _do_app(self, app) -> None:
        self.say(f"Opening {app.name}.")
        print(f"> Launched {launch(app)}")

    def _do_folder(self, spoken: str) -> None:
        folder = open_folder(resolve_folder(spoken))
        self.say(f"Opening {folder.name}.")
        print(f"> Opened folder {folder}")

    # --------------------------------------------------------------- files

    def _workspace(self) -> workspace.Workspace | None:
        """The project to search, asking which one when it cannot be detected."""
        found = workspace.detect()
        if found is not None:
            return found
        options = workspace.projects()
        if not options:
            self.say("I could not work out which project to search.")
            return None
        names = ", ".join(p.name for p in options[:6])
        answer_text = self._ask(
            f"Which project should I look in? I can see {names}."
        )
        return self._project_named(answer_text, options)

    def _project_named(self, answer_text: str, options) -> workspace.Workspace | None:
        """Match a spoken project name strictly: a vague answer picks nothing.

        A loose match let the single word "one" select whichever project happened
        to contain that character, which is worse than asking again.
        """
        wanted = re.sub(r"[^a-z0-9]", "", (answer_text or "").lower())
        if len(wanted) < 3:
            self.say("I did not catch which project. Please say more of its name.")
            return None
        flattened = [(option, re.sub(r"[^a-z0-9]", "", option.name.lower())) for option in options]
        exact = [option for option, flat in flattened if flat == wanted]
        partial = [option for option, flat in flattened if flat != wanted and wanted in flat]
        chosen = exact or partial
        if len(chosen) == 1:
            return workspace.Workspace(chosen[0], "the project you named")
        if len(chosen) > 1:
            self.say("More than one project matches that. Please say the full name.")
            return None
        self.say(f"I do not have a project matching '{answer_text}'.")
        return None

    def _search_budget(self) -> float:
        try:
            return max(2.0, float(os.getenv("SEARCH_SECONDS", "") or 25.0))
        except ValueError:
            return 25.0

    def _do_file(self, request: FileRequest, confirm_first: bool = False) -> None:
        if request.current_file:
            space = self._workspace()
            if space is not None:
                self._open_current_file(space)
            return

        roots = approved_roots()
        if not roots:
            self.say("I do not have any folder I am allowed to search.")
            return
        thing = "folder" if request.wants_folder else "file"
        print(f"> Searching {', '.join(r.label for r in roots[:5])}")
        result = search_roots(
            request.query, roots, budget_s=self._search_budget(), should_stop=self._stop_run.is_set
        )
        if result.unreadable:
            print(f"> Skipped {len(result.unreadable)} folder(s) I could not read")
        if result.stopped_early:
            print("> There was a lot to look through, so I searched as far as I could")

        if not result.matches:
            # Only now is the user asked, and only for somewhere else to look.
            self._search_elsewhere(request, thing, result)
            return
        print(f"> Looked at {result.scanned} files in {result.where or 'the approved folders'}")
        self._offer(result, thing, confirm_first)

    def _offer(self, result, thing: str, confirm_first: bool) -> None:
        chosen = result.best
        if not result.confident or confirm_first:
            chosen = self._choose_match(result, thing)
            if chosen is None:
                return
        self._open_match(chosen)

    def _search_elsewhere(self, request: FileRequest, thing: str, result) -> None:
        """Nothing in the approved folders, so ask where else to look."""
        where = result.where or "your project, Documents, Downloads or Desktop"
        self.say(f"I could not find that {thing} in {where}.")
        answer_text = self._ask("Say another folder to search, or say cancel.")
        if not answer_text or re.search(r"\b(?:cancel|stop|never\s*mind|no)\b", answer_text, re.IGNORECASE):
            self.say("All right, I have stopped looking.")
            return
        extra = self._folder_named(answer_text)
        if extra is None:
            return
        print(f"> Searching {extra.path}")
        wider = search_roots(
            request.query, [extra], budget_s=self._search_budget(), should_stop=self._stop_run.is_set
        )
        if not wider.matches:
            self.say(f"I could not find that {thing} in {extra.path.name} either.")
            return
        self._offer(wider, thing, confirm_first=False)

    def _folder_named(self, spoken: str) -> Root | None:
        """Turn a spoken folder into an approved root, or explain why not."""
        candidate = Path(spoken.strip().strip('"').rstrip(". "))
        if not candidate.is_absolute():
            match = [
                root for root in approved_roots()
                if re.sub(r"[^a-z0-9]", "", root.path.name.lower())
                == re.sub(r"[^a-z0-9]", "", candidate.name.lower())
            ]
            if match:
                return match[0]
            self.say(f"I do not know a folder called '{spoken}'. Say its full path instead.")
            return None
        try:
            safe = assert_openable(candidate)
        except FileSafetyError as exc:
            self.report(str(exc))
            return None
        if not safe.is_dir():
            self.say(f"{safe} is not a folder I can search.")
            return None
        return Root(safe, safe.name)

    def _shown(self, path: Path) -> str:
        """A short, readable path: relative to its approved root where possible."""
        for root in approved_roots():
            try:
                return f"{root.path.name}/{path.relative_to(root.path).as_posix()}"
            except ValueError:
                continue
        return str(path)

    def _open_match(self, match) -> None:
        safe = assert_openable(match.path)
        if match.is_dir:
            open_folder_anywhere(safe)
            self.say(f"Opening the {safe.name} folder.")
            print(f"> Opened folder {safe}")
            return
        used = open_file(safe)
        self.say(f"Opening {safe.name} in {used}.")
        print(f"> Opened {self._shown(safe)} ({match.reason or 'best match'})")

    def _choose_match(self, result, thing: str):
        """Ask which of several matches was meant. Never guesses silently."""
        shortlist = result.matches[:4]
        if len(shortlist) == 1:
            match = shortlist[0]
            return match if self._approve(f"Did you mean {self._shown(match.path)}?") else None

        if not result.by_name:
            # Only for a description, and only to order what Thor already found.
            picked = rank_candidates(
                result.matches[0].reason and thing or thing,
                [self._shown(m.path) for m in shortlist],
            )
            if picked is not None:
                match = shortlist[picked]
                if self._approve(f"Did you mean {self._shown(match.path)}?"):
                    return match
                return None

        self.say(f"I found more than one {thing}. Which one did you mean?")
        for number, match in enumerate(shortlist, 1):
            print(f"  {number}. {self._shown(match.path)}  ({match.reason})")
        reply = self._ask("Say the number, or say cancel.")
        return self._match_for_reply(reply, shortlist)

    @staticmethod
    def _match_for_reply(reply: str, shortlist):
        spoken = (reply or "").strip().lower()
        if not spoken:
            return None
        words = {"one": 1, "first": 1, "two": 2, "second": 2, "three": 3, "third": 3, "four": 4, "fourth": 4}
        number = None
        digits = re.search(r"\d+", spoken)
        if digits:
            number = int(digits.group())
        else:
            for word, value in words.items():
                if re.search(rf"\b{word}\b", spoken):
                    number = value
                    break
        if number is not None and 1 <= number <= len(shortlist):
            return shortlist[number - 1]
        flat = re.sub(r"[^a-z0-9]", "", spoken)
        if len(flat) >= 3:
            for match in shortlist:
                if flat in re.sub(r"[^a-z0-9]", "", str(match.path).lower()):
                    return match
        return None

    def _open_current_file(self, space) -> None:
        recent = workspace.recent_files(space.root, limit=3)
        if not recent:
            self.say(
                "I cannot tell which file you have open. Say the file name instead, "
                "for example: open local_stt.py."
            )
            return
        shown = recent[0].relative_to(space.root).as_posix()
        # VS Code's history is not the live editor, so this is always confirmed.
        if self._approve(f"The most recent file I can see is {shown}. Open that one?"):
            used = open_file(recent[0])
            self.say(f"Opening {recent[0].name} in {used}.")
            print(f"> Opened {shown}")

    def _ask(self, question: str) -> str:
        """Ask for an answer in words, by voice or typing."""
        self._drop_queued_input()
        self.say(question)
        if self._dual_mode:
            try:
                return self._inbox.get(timeout=25).strip()
            except queue.Empty:
                return ""
        if self.voice and self.recorder is not None:
            self.speaker.wait_until_idle()
            time.sleep(ECHO_TAIL_S)
            return (self._listen_once(timeout_s=10.0) or "").strip()
        try:
            return input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return ""

    def _do_answer(self, question: str) -> None:
        print("> Thinking (local model)...")
        self.say(answer(question))

    def _interpret(self, decision) -> None:
        """Let the local model suggest what was meant. It only suggests: the action
        must be on an allowlist and the user must say yes before anything happens."""
        if contains_secret(decision.text):
            self.say("That looks like it contains a password or card number, so I will not process it.")
            return
        print("> Thinking (local model)...")
        try:
            guess = interpret(decision.text)
        except LLMUnavailable as exc:
            self.say(f"{decision.reason} {exc}")
            return
        except LLMInvalidResponse as exc:
            print(f"> Rejected model reply: {exc}")
            self.say(decision.reason)
            return

        if guess.action == "answer":
            self._do_answer(decision.text)
        elif guess.action == "open_app":
            app = APPS_BY_KEY[guess.target]
            if self._approve(f"Did you want me to open {app.name}?"):
                self._do_app(app)
        elif guess.action == "open_website":
            site = SITES_BY_KEY[guess.target]
            if self._approve(f"Did you want me to open {site.name}?"):
                self._do_browser(BrowserCommand(Action.NAVIGATE, site=site))
        elif guess.action == "open_browser":
            if self._approve("Did you want me to open Chrome?"):
                self._do_browser(BrowserCommand(Action.OPEN_BROWSER))
        elif guess.action == "open_file":
            self._do_file(
                FileRequest(Query(filename=guess.target, folder_hint=guess.folder_hint,
                                  description=guess.description)),
                confirm_first=True,
            )
        elif guess.action == "open_current_file":
            self._do_file(FileRequest(Query(), current_file=True))
        elif guess.action == "open_folder":
            name = f"the {guess.target} folder" if guess.target else "my project folder"
            if self._approve(f"Did you want me to open {name}?"):
                self._do_folder(f"open {name}")
        else:
            self.say(decision.reason)

    def _drop_queued_input(self) -> None:
        # Input queued before a question is asked cannot be an answer to it.
        while self._dual_mode and not self._inbox.empty():
            print(f"> Ignored, said before I asked: {self._inbox.get_nowait()}")

    def _approve(self, question: str) -> bool:
        self._drop_queued_input()
        approved = self._confirm(question, allow_auto=False)
        if not approved:
            self.say("Okay, I will not.")
        return approved

    def _do_browser(self, command) -> None:
        if command.action is Action.OPEN_BROWSER:
            self.chrome.start()
            self.chrome.open_blank()
            self.say("Chrome is open.")
            return

        site = command.site
        self.say(f"Opening {site.name}.")  # spoken while the page loads
        self.chrome.start()
        if command.action is Action.NAVIGATE:
            self.chrome.navigate(site)
            print(f"> Opened {site.name} ({site.url})")
            if command.ignored:
                self.say(
                    f"I opened {site.name}, but I did not understand '{command.ignored}', so I typed nothing."
                )
            return

        self.chrome.ensure_open(site)  # stays in the current chat if already there
        print(f"> Opened {site.name} ({site.url}); looking for the message box")
        landed = self.chrome.fill_prompt(site, command.prompt)
        label = "as dictated" if command.verbatim else "tidied for clarity"
        print(f"> Verified in the {site.name} box ({label}), not sent:\n  {landed}")

        if not command.submit:
            self.say(f"I typed it into {site.name} but did not send it.")
            return

        self._drop_queued_input()
        if self._confirm(f"Shall I send this to {site.name}?"):
            self.chrome.send(site)
            self.say("Sent.")
        else:
            print("> Left unsent. It is sitting in the box for you to review.")
            self.say("I left it unsent so you can review it.")

    def _confirm(self, question: str, allow_auto: bool = True) -> bool:
        # AUTO_SEND approves sending prompts only, never an action the model guessed.
        auto = allow_auto and flag("AUTO_SEND")
        if self._dual_mode:
            if auto:
                print("[confirm] AUTO_SEND is on, proceeding without asking.")
                return True
            self.say(question)
            try:
                heard = self._inbox.get(timeout=20)
            except queue.Empty:
                self.say("I did not catch an answer, so I will leave it.")
                return False
            print(f"You: {heard}")
            return is_yes(heard)

        if not (self.voice and self.recorder is not None):
            return confirm(question, preapproved=auto)
        if auto:
            print("[confirm] AUTO_SEND is on, sending without asking.")
            return True
        self.say(question)
        self.speaker.wait_until_idle()
        time.sleep(ECHO_TAIL_S)
        heard = self._listen_once(timeout_s=8.0)
        if heard is None:
            self.say("I did not catch an answer, so I will leave it.")
            return False
        print(f"You: {heard}")
        return is_yes(heard)

    # ------------------------------------------------------------------- loops

    def run_voice(self) -> int:
        if self.recorder is None:
            self.report("No microphone is set up, so voice mode is unavailable.")
            return 1
        self.say(GREETING)
        self._start_barge_in_watch()
        try:
            while True:
                self.speaker.wait_until_idle()
                time.sleep(ECHO_TAIL_S)
                try:
                    heard = self._listen_once(timeout_s=None)
                except MicrophoneError as exc:
                    self.report(str(exc))
                    return 1
                if heard is None:
                    continue
                print(f"You: {heard}")
                if not self.handle(heard):
                    break
            self.speaker.wait_until_idle(timeout=10)
            return 0
        except KeyboardInterrupt:
            self.speaker.interrupt()
            print("\nThor: Stopping.")
            return 0
        finally:
            self._stop_watching.set()

    def run_text(self) -> int:
        print("Thor (typed mode). Enter a command, or 'quit' to exit.")
        while True:
            try:
                line = input("command> ").strip()
            except (EOFError, KeyboardInterrupt):
                return 0
            if not line:
                continue
            if not self.handle(line):
                return 0

    def run(self) -> int:
        """Accept spoken and typed commands at the same time, neither blocking the other."""
        self._dual_mode = True
        self.say(GREETING)
        self._start_barge_in_watch()

        producers = [threading.Thread(target=self._text_producer, name="thor-text-in", daemon=True)]
        if self.recorder is not None:
            producers.append(threading.Thread(target=self._voice_producer, name="thor-voice-in", daemon=True))
            print("Listening. You can also type a command and press Enter at any time.")
        else:
            print("! No microphone detected, so only typed commands will work.")
        for producer in producers:
            producer.start()

        try:
            while True:
                try:
                    heard = self._inbox.get(timeout=0.5)
                except queue.Empty:
                    continue
                print(f"You: {heard}")
                if not self.handle(heard):
                    break
            self.speaker.wait_until_idle(timeout=10)
            return 0
        except KeyboardInterrupt:
            self.speaker.interrupt()
            print("\nThor: Stopping.")
            return 0
        finally:
            self._stop_run.set()
            self._stop_watching.set()

    def _voice_producer(self) -> None:
        while not self._stop_run.is_set():
            self.speaker.wait_until_idle()
            time.sleep(ECHO_TAIL_S)
            try:
                # Long, so the microphone is not repeatedly closed and reopened;
                # should_stop ends it early when Thor speaks or shuts down.
                heard = self._listen_once(timeout_s=IDLE_LISTEN_S)
            except MicrophoneError as exc:
                self.report(str(exc))
                return
            if heard:
                self._inbox.put(heard)

    def _text_producer(self) -> None:
        while not self._stop_run.is_set():
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if line:
                self._inbox.put(line)

    def _listen_once(self, timeout_s: float | None) -> str | None:
        with self._mic_lock:
            said_before = self._utterances
            talking = not self.speaker.wait_until_idle(timeout=0)
            self.recorder.should_stop = lambda: self._stop_run.is_set() or (
                not talking and self._utterances != said_before
            )
            audio = self.recorder.listen(timeout_s=timeout_s)
        if audio is None:
            return None
        # A capture that was open while Thor spoke would feed Thor its own voice.
        if talking or self._utterances != said_before or not self.speaker.wait_until_idle(timeout=0):
            print("> Ignored audio recorded while I was speaking.")
            return None
        try:
            # Looked up at call time so tests can substitute `transcribe`.
            transcript = self._gate.submit(audio, self._request_reason(), lambda a: transcribe(a))
        except TranscriptionError as exc:
            self.report(str(exc))
            return None
        if transcript is None or not transcript.text:
            return None
        if transcript.uncertain:
            self.say(f"Sorry, {transcript.reason}. Could you say that again?")
            return None
        log_stage(9, f"'{transcript.text}' -> router")
        return transcript.text

    def _request_reason(self) -> str:
        info = getattr(self.recorder, "last_utterance", None)
        if not info:
            return "speech captured"
        return (
            f"voice detected (peak {info['peak']:.3f} > threshold {info['threshold']:.3f}, "
            f"{info['voiced_ms']} ms voiced)"
        )

    def _start_barge_in_watch(self) -> None:
        """Optionally stop speaking when the user starts talking over Thor.

        Off by default: with loudspeakers the microphone hears Thor itself, so
        this is only dependable with headphones.
        """
        if not flag("BARGE_IN") or self.recorder is None:
            return

        def watch() -> None:
            while not self._stop_watching.is_set():
                if not self.speaker.speaking:
                    time.sleep(0.1)
                    continue
                if self._mic_lock.acquire(blocking=False):
                    try:
                        if self.recorder.hears_speech(window_s=0.4) and self.speaker.speaking:
                            self.speaker.interrupt()
                    except MicrophoneError:
                        return
                    finally:
                        self._mic_lock.release()

        threading.Thread(target=watch, name="thor-barge-in", daemon=True).start()

    def close(self) -> None:
        self._stop_watching.set()
        self.chrome.stop()
        self.speaker.shutdown()


def build(voice: bool) -> Thor:
    """Wire up Thor, degrading to text or silence rather than refusing to start."""
    speaker = build_speaker() if voice or flag("SPEAK_IN_TEXT_MODE") else SilentSpeaker()
    recorder = None
    if voice:
        try:
            recorder = Recorder(device=_configured_device())
        except MicrophoneError as exc:
            print(f"! {exc}")
            if available_microphones():
                print("  Detected inputs: " + ", ".join(n for _, n in available_microphones()[:4]))
    if recorder is not None:
        try:
            recorder.measure_noise(1.0)  # before the greeting, while the room is quiet
        except MicrophoneError as exc:
            print(f"! {exc}")
        print(f"> Speech-to-text: {provider.describe()}")
        provider.preload()
    return Thor(speaker=speaker, recorder=recorder, voice=voice and recorder is not None)


def _configured_device() -> int | str | None:
    raw = os.getenv("MIC_DEVICE", "").strip()
    if not raw:
        return None
    return int(raw) if raw.isdigit() else raw
