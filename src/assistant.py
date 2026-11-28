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
import threading
import time

from src.audio.recorder import MicrophoneError, Recorder, available_microphones
from src.browser.chrome_controller import BrowserError, ChromeController
from src.commands.answering import AnswerError, answer
from src.browser.websites import SITES_BY_KEY
from src.commands.parser import Action, BrowserCommand
from src.commands.router import Intent, is_yes, route
from src.diagnostics import log_stage
from src.llm.client import LLMInvalidResponse, LLMUnavailable
from src.llm.interpreter import contains_secret, interpret
from src.speech.request_gate import TranscriptionGate
from src.speech import provider
from src.speech.provider import transcribe
from src.speech.stt import TranscriptionError
from src.speech.tts import SilentSpeaker, build_speaker
from src.system.applications import APPS_BY_KEY, ApplicationError, launch
from src.system.file_navigation import FileNavigationError, open_folder, resolve_folder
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
            elif decision.intent is Intent.FOLDER:
                self._do_folder(decision.text)
            elif decision.intent is Intent.QUESTION:
                self._do_answer(decision.text)
        except (
            BrowserError,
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
