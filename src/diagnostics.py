"""Opt-in stage logging for the microphone-to-command pipeline.

Set VOICE_DEBUG=1 in .env to see every stage of a spoken command: device
selection, recording start, captured audio level versus the VAD threshold,
voice-activity detection, the completed utterance, the Whisper request and
response, and the text handed to the router. Off by default so normal runs
stay quiet.
"""

from __future__ import annotations

import os

STAGES = {
    1: "mic device",
    2: "recording started",
    3: "samples captured",
    4: "audio level",
    5: "voice activity detected",
    6: "recording completed",
    7: "whisper request sent",
    8: "transcription received",
    9: "passed to router",
}


def enabled() -> bool:
    return os.getenv("VOICE_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def log_stage(number: int, detail: str = "") -> None:
    if not enabled():
        return
    label = STAGES.get(number, "?")
    suffix = f": {detail}" if detail else ""
    print(f"[voice {number}/9 {label}]{suffix}")
