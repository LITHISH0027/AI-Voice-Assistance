"""Record your own commands once, then compare speech models on the same audio.

    python -m tools.stt_compare record      you speak each phrase; saved to recordings\\
    python -m tools.stt_compare compare     run every installed model over them

Saving audio happens only when you run `record`. The files stay in recordings\\
(ignored by git) until you remove them. Nothing is downloaded or sent anywhere:
a model that is not already in models\\ is skipped.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("base.en", "small.en")

# phrase to say -> what Thor should do with it
PHRASES = {
    "Open ChatGPT and ask it to explain Redis.": "type_prompt chatgpt 'explain redis' send",
    "Explain Redis.": "question",
    "Open ChatGPT.": "navigate chatgpt",
    "Open ChatGPT and explain Redis.": "type_prompt chatgpt 'explain redis'",
    "Enter this prompt in ChatGPT: explain Redis caching.": "type_prompt chatgpt 'explain redis caching'",
}


def words(text: str) -> list[str]:
    return "".join(c if c.isalnum() else " " for c in text.lower()).split()


def word_errors(expected: str, heard: str) -> int:
    a, b = words(expected), words(heard)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def action_of(text: str) -> str:
    """What the real router would do with this text. Nothing is executed."""
    from src.commands.router import route

    decision = route(text)
    command = decision.browser
    if command is None:
        return decision.intent.value
    parts = [command.action.value, command.site.key if command.site else ""]
    if command.prompt:
        parts.append(f"'{' '.join(words(command.prompt))}'")
    if command.submit:
        parts.append("send")
    return " ".join(p for p in parts if p)


def verdict(expected_text: str, wanted: str, heard: str) -> str:
    if action_of(heard) == wanted:
        return "correct action"
    if action_of(expected_text) == wanted:
        return "TRANSCRIPTION error"
    return "ROUTER error"


def record(folder: Path) -> int:
    from dotenv import load_dotenv

    from src.audio.recorder import Recorder

    load_dotenv(ROOT / ".env")
    recorder = Recorder()
    print("Stay quiet for a moment...")
    recorder.measure_noise(1.0)
    folder.mkdir(parents=True, exist_ok=True)
    for number, phrase in enumerate(PHRASES, 1):
        input(f'\n{number}/{len(PHRASES)}  Press Enter, then say: "{phrase}"')
        audio = recorder.listen(timeout_s=8)
        if audio is None:
            print("  nothing captured; run record again to retry")
            continue
        name = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{number}"
        wavfile.write(f"{name}.wav", 16_000, (np.clip(audio, -1, 1) * 32767).astype(np.int16))
        Path(f"{name}.txt").write_text(phrase, encoding="utf-8")
        print(f"  saved {len(audio) / 16000:.1f} s to {name}.wav")
    return 0


def _memory_mb() -> float:
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.wintypes.DWORD), ("faults", ctypes.wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "pagefile", "peak_pagefile")
        ]

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.c_void_p, ctypes.wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return counters.peak / 2**20


def worker(folder: Path) -> int:
    """One model per process, so each memory figure is its own."""
    from src.speech.local_stt import engine

    started = time.monotonic()
    engine.load()
    result = {"load_s": time.monotonic() - started, "items": []}
    for wav in sorted(folder.glob("*.wav")):
        _, samples = wavfile.read(wav)
        audio = samples.astype(np.float32) / 32767
        started = time.monotonic()
        heard = engine.transcribe(audio)  # the same code path Thor uses
        result["items"].append(
            {"file": wav.name, "heard": heard.text, "uncertain": heard.uncertain, "seconds": time.monotonic() - started}
        )
    result["peak_mb"] = _memory_mb()
    print(json.dumps(result))
    return 0


def compare(folder: Path) -> int:
    clips = sorted(folder.glob("*.wav"))
    if not clips:
        print(f"No recordings in {folder}. Run: python -m tools.stt_compare record")
        return 1
    for model in MODELS:
        model_folder = ROOT / "models" / f"faster-whisper-{model}"
        print(f"\n=== {model}")
        if not (model_folder / "model.bin").is_file():
            print(
                "  not installed, skipped. To download it yourself:\n"
                f"  venv\\Scripts\\python -c \"from faster_whisper import download_model; "
                f"download_model('{model}', output_dir=r'models\\faster-whisper-{model}')\""
            )
            continue
        done = subprocess.run(
            [sys.executable, "-m", "tools.stt_compare", "worker", "--dir", str(folder.resolve())],
            cwd=ROOT, capture_output=True, text=True, env={**os.environ, "LOCAL_STT_MODEL_DIR": str(model_folder)},
        )
        if done.returncode:
            print("  failed:", done.stderr.strip().splitlines()[-1:])
            continue
        result = json.loads(done.stdout.strip().splitlines()[-1])
        errors = total = right = 0
        for item in result["items"]:
            expected = (folder / item["file"]).with_suffix(".txt").read_text(encoding="utf-8").strip()
            wanted = PHRASES.get(expected, action_of(expected))
            outcome = verdict(expected, wanted, item["heard"])
            errors += word_errors(expected, item["heard"])
            total += len(words(expected))
            right += outcome == "correct action"
            print(f"  said  {expected!r}\n  heard {item['heard']!r}  [{item['seconds']:.2f}s] {outcome}")
        seconds = [item["seconds"] for item in result["items"]]
        print(
            f"  correct actions {right}/{len(seconds)} | word errors {errors}/{total} | "
            f"median {np.median(seconds):.2f}s | load {result['load_s']:.1f}s | peak RAM {result['peak_mb']:.0f} MB"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("record", "compare", "worker"))
    parser.add_argument("--dir", type=Path, default=ROOT / "recordings")
    args = parser.parse_args()
    return {"record": record, "compare": compare, "worker": worker}[args.command](args.dir)


if __name__ == "__main__":
    raise SystemExit(main())
