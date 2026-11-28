"""Entry point for Thor.

    python -m src.main                     listen for both speech and typed commands at once
    python -m src.main --text              typed commands only, microphone not used
    python -m src.main "Open ChatGPT"      run one command and exit
    python -m src.main --calibrate         measure room noise and show the threshold
    python -m src.main --devices           list microphones
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv

from src.assistant import Thor, build
from src.speech.tts import SilentSpeaker

load_dotenv()


def main(argv: list[str]) -> int:
    flags = {a for a in argv if a.startswith("--")}
    words = [a for a in argv if not a.startswith("--")]

    if "--devices" in flags:
        return _list_devices()
    if "--calibrate" in flags:
        return _calibrate()

    if words:
        thor = build(voice=False)
        try:
            thor.handle(" ".join(words))
            return 0
        finally:
            thor.close()

    thor = build(voice="--text" not in flags)
    try:
        return thor.run()
    finally:
        thor.close()


def _list_devices() -> int:
    from src.audio.recorder import available_microphones

    found = available_microphones()
    if not found:
        print("! No microphone inputs were found.")
        return 1
    print("Microphone inputs (set MIC_DEVICE to one of these numbers):")
    for index, name in found:
        print(f"  {index:>3}  {name}")
    return 0


def _calibrate() -> int:
    from src.assistant import _configured_device
    from src.audio.recorder import MicrophoneError, Recorder

    try:
        recorder = Recorder(device=_configured_device())
        print("Stay quiet for two seconds while the room is measured...")
        ceiling = recorder.measure_noise(seconds=2.0)
    except MicrophoneError as exc:
        print(f"! {exc}")
        return 1
    print(f"Room noise ceiling: {ceiling:.4f}")
    print(f"Speech threshold:   {recorder.threshold:.4f}  (noise x {recorder.config.threshold_mult})")
    if ceiling * recorder.config.threshold_mult > recorder.config.min_rms:
        print("The threshold is set by your room noise. If Thor keeps triggering on")
        print("background sound, raise VAD_THRESHOLD_MULT in .env.")
    else:
        print(f"The threshold is set by VAD_MIN_RMS ({recorder.config.min_rms}).")
        print("If Thor cannot hear you, lower VAD_MIN_RMS in .env.")
    return 0


def handle(text: str, chrome) -> None:
    """Run one command against an existing browser session, without speaking."""
    Thor(chrome=chrome, speaker=SilentSpeaker(), voice=False).handle(text)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
