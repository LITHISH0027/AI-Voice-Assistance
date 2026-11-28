# Thor

A continuous voice assistant for Windows. Thor greets you, listens through the
microphone, transcribes what you said with OpenAI Whisper, carries out the
command, and speaks its reply aloud, then keeps listening.

## Setup

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

Put an `OPENAI_API_KEY` in `.env`. Chrome is driven through Playwright's
`channel="chrome"`, so it uses the Google Chrome already installed; nothing is
downloaded. Speech output uses Windows SAPI, which needs no extra install.

## Running

```powershell
venv\Scripts\python -m src.main              # continuous voice conversation
venv\Scripts\python -m src.main --text       # typed commands, same handler
venv\Scripts\python -m src.main "Open ChatGPT"   # one command, then exit
venv\Scripts\python -m src.main --devices    # list microphones
venv\Scripts\python -m src.main --calibrate  # measure room noise
```

Thor starts talking on its own: *"Hi, I'm Thor. How can I help you?"* No wake
word is needed per command, though you can say "Thor" if you like. Thor keeps
listening until you say **"Thor, stop listening"**, **"Thor, sleep"**, **"quit"**,
or **"goodbye"**.

### Tuning the microphone

Run `--calibrate` in your normal working environment. It measures the room's
noise ceiling and shows the speech threshold derived from it. If Thor keeps
waking on background noise, raise `VAD_THRESHOLD_MULT`; if it cannot hear you,
lower `VAD_MIN_RMS`.

## Local speech-to-text (optional)

OpenAI Whisper is still the default. To transcribe on this computer instead,
install the package and download the model once:

```powershell
venv\Scripts\pip install faster-whisper==1.2.1
venv\Scripts\python -c "from faster_whisper import download_model; download_model('base.en', output_dir=r'models\faster-whisper-base.en')"
```

Then set these in `.env`:

```
STT_PROVIDER=local
STT_FALLBACK=none
```

Thor loads the model only from that folder and never downloads at startup. With
`local`, audio goes to OpenAI only if you also set `STT_FALLBACK=openai`. Audio is
kept in memory and never saved. The model is English only.

On an i5-10300H, `base.en` int8 took about 1 s per command (about 1.6 s while
Qwen was generating) and used 170-300 MB of RAM.

### Finding files by voice

Thor searches **one project**, not the whole drive: the folder open in VS Code,
or `THOR_WORKSPACE` if you set it, and it asks which project when it cannot tell.
Dependency and build folders (`venv`, `.git`, `__pycache__`, `node_modules`,
`models`) are skipped.

A file is found by name, by a folder hint, or by what it does — descriptions are
matched against file names and the first part of each file's text, so "the file
that handles microphone recording" finds `src/audio/recorder.py`. One clear match
opens; several matches are listed for you to pick by number; nothing is guessed.

Code files open with `code -r`, which reuses the VS Code window you already have
rather than starting a second one. **Thor only opens and reads.** Anything that
would create, change, rename, move, or delete a file is refused outright, and
`delete local_stt.py` is blocked before any search happens.

### Comparing speech models on your own voice

Close Thor first, so it does not act on what you say.

```powershell
venv\Scripts\python -m tools.stt_compare record    # say five phrases
venv\Scripts\python -m tools.stt_compare compare   # base.en and small.en, if installed
```

`record` is the only thing that saves audio, into `recordings\` (ignored by git).
`compare` shows what each model heard, whether a miss was a transcription or a
routing error, latency, and peak memory. It never downloads a model.

## Local AI model (Ollama)

General questions and loosely worded requests go to `qwen2.5:3b` through the
Ollama server on this machine. Nothing is sent to a cloud model, and Thor never
starts Ollama or downloads a model.

```powershell
ollama list                 # works if the server is already running
ollama serve                # only if it is not
ollama pull qwen2.5:3b      # only if the model is not listed
```

Fixed commands are handled first and never use the model. For anything the router
does not understand, the model may only name an allowlisted app or website, Chrome,
a folder inside the trusted root, or say the request is unsupported. **Thor asks
before acting on that guess**, because a small model can misread you. If Ollama
is stopped or slow, Thor says the local model is unavailable and carries on.

Limits: on CPU the first answer takes about 25 s and later ones 5-15 s, and Thor
handles nothing else meanwhile. Each request is independent (no conversation
memory). There are no weather, news, market or clock tools. Answers can be wrong.

## What you can say

| Spoken command | What happens |
| --- | --- |
| `Open Chrome.` | Opens Thor's Chrome window |
| `Open ChatGPT.` / `Open Gemini.` / `Open Claude.` | Opens that site |
| `Open the AWS website.` / `Open the AWS console.` | Opens AWS or the console |
| `Open VS Code.` / `Open Notepad.` / `Open the calculator.` | Launches that app |
| `Open my project folder.` | Opens `TRUSTED_PROJECTS_DIR` in Explorer |
| `Open local_stt.py.` | Finds it anywhere in the current project and opens it in VS Code |
| `Open the local_stt.py file in the speech folder.` | Same, preferring a match under `speech` |
| `Open the file that handles microphone recording.` | Matches names and each file's own description |
| `Open the folder where the speech files are stored.` | Opens that folder in Explorer |
| `Open the file I'm working on.` | Offers the most recent file VS Code recorded, and confirms |
| `Open the voice assistance folder.` | Opens that subfolder of the trusted root |
| `Go to Gemini and type: What is machine learning?` | Types it exactly and leaves it unsent |
| `Enter this prompt in ChatGPT: explain Redis caching.` | Types it and leaves it unsent |
| `Open ChatGPT and ask it to explain Redis.` | Types `Explain Redis.`, then asks before sending |
| `Send this to ChatGPT: write a Python program to sort a list.` | Types it, then asks before sending |
| `Thor, open Gemini and ask what is artificial intelligence.` | Tidies the question, types it, asks before sending |
| `What is Redis?` | Thor answers aloud and keeps listening |
| `Open AWS.` | Asks whether you meant the homepage or the console |
| `Thor, stop listening.` | Ends the conversation |

Voice and typed input go through the same `Thor.handle()` method, so both behave
identically.

### Questions versus commands

`Open Gemini` opens the site. `What is Gemini?` is answered aloud instead, since
it is phrased as a question rather than a command. An alias mentioned inside an
ordinary sentence does not trigger anything: *"I really dislike Gemini"* and
*"delete all my files"* both produce a question back, not an action.

### Prompt wording

`ask`, `tell`, and a bare `explain…` are tidied: capital letter, end punctuation,
"what Redis is" becomes "What is Redis?", and a repeated "to Gemini" is dropped.
Only questions about changing facts (current, latest, today, price, rate) get a
request for the date and source. `type`, `enter`, `write`, and `paste` mean you
dictated exact text, which is used verbatim. Set `REFINE_PROMPTS=false` to
disable the tidying.

Only `ask`, `tell`, `send`, `submit` and `search for` lead to sending, and always
after a yes. `type`, `enter`, `write`, `paste` and `put` never send. If the site is
already open, Thor types into that tab.

## How it works

| Stage | Implementation |
| --- | --- |
| Microphone capture | `sounddevice`, 30 ms frames, resampled to 16 kHz with `scipy` |
| Voice activity detection | Energy threshold calibrated against the room's noise ceiling ([src/audio/recorder.py](src/audio/recorder.py)) |
| Speech to text | OpenAI Whisper, `verbose_json` so low-confidence results can be challenged ([src/speech/stt.py](src/speech/stt.py)) |
| Intent routing | [src/commands/router.py](src/commands/router.py) over the existing browser parser |
| Speech output | Windows SAPI on a dedicated thread ([src/speech/tts.py](src/speech/tts.py)) |

Only complete utterances are sent to Whisper: capture stops after a pause rather
than recording fixed-length clips.

### Talking and listening at the same time

Speech output runs on its own thread, so `say()` returns immediately and Thor
stays responsive while talking. Thor speaks "Opening Gemini." *while* the page is
actually loading.

The microphone is reopened only once speech has finished, plus a short tail, so
Thor never transcribes its own voice as a new command. One loop drives listening
and speaking in sequence, so two recordings or two replies cannot overlap.

`Speaker.interrupt()` genuinely stops speech mid-sentence and discards anything
queued. Setting `BARGE_IN=true` wires that to the microphone so talking over Thor
cuts it off — **this part is untested**, and with loudspeakers the microphone
hears Thor itself, so it is only dependable with headphones. It is off by default.

## Safety

- Spoken text is never passed to a shell. It is classified, and only a match in
  an explicit registry launches anything.
- An app or site name must be a command (`open…`, `go to…`) or the whole
  utterance. A name buried in a sentence does nothing.
- Prompts are typed into a page but **never submitted** without approval. In
  voice mode Thor asks aloud; only a clear "yes" counts, and silence or an
  unclear reply leaves the text unsent.
- Text resembling a password, card number, secret key, or one-time code is
  refused before it is typed.
- Folder commands are restricted to `TRUSTED_PROJECTS_DIR`. Nothing is deleted,
  moved, or modified; folders are only revealed in Explorer.
- Browser navigation is limited to hosts of a registered site.
- If Whisper is unsure of what it heard, Thor asks you to repeat rather than
  guessing.

Thor never types credentials, solves CAPTCHAs, bypasses authentication, or makes
purchases.

### Signing in

Thor uses its own persistent Chrome profile, by default
`%USERPROFILE%\.voice-assistant\chrome-profile`, so your everyday browser is
untouched. Sign in to ChatGPT, Gemini, Claude, or AWS by hand in Thor's window
once; the session is reused. Website passwords are never stored in `.env`.

If Thor's Chrome window is already open, a second launch fails with a message
saying so: close that window first.

## Errors Thor recovers from

Missing microphone, denied microphone permission, missing `OPENAI_API_KEY`,
Whisper request failures, no speech, empty or low-confidence transcription,
speech-output failure (it falls back to printing), no network, unsupported
commands, and an app that is not installed. Each is reported and the
conversation continues, except a dead microphone, which ends voice mode.

## Tests

```powershell
venv\Scripts\python -m pytest                      # offline, no API or hardware
$env:LIVE_AUDIO_TESTS=1;   venv\Scripts\python -m pytest -k "speaker or interrupt or microphone"
$env:LIVE_VOICE_TESTS=1;   venv\Scripts\python -m pytest tests\test_voice_live.py
$env:LIVE_BROWSER_TESTS=1; venv\Scripts\python -m pytest tests\test_browser_live.py
```

Voice activity detection is tested deterministically in
[tests/test_vad.py](tests/test_vad.py) by feeding in synthetic frames, so results
do not depend on how quiet your room is. The live voice tests synthesize speech
with Windows SAPI, send that audio to the real Whisper API, and assert on the
routing, so the speech path can be checked without anyone talking to the machine.

### What is verified, and what is not

Verified by running it: speech output including real mid-sentence interruption;
microphone capture and noise calibration; the VAD start/stop decisions; intent
routing for every command in the table above; the safety gates; the error paths;
and all browser automation.

Local model answers and intent guesses were checked by hand against
`qwen2.5:3b`; the automated tests mock Ollama.

**Not verified: Whisper transcription, and therefore voice-to-model end to end.**
The configured OpenAI account has no credits remaining, so every transcription
call returns HTTP 429. Add credits and re-run `LIVE_VOICE_TESTS=1` to confirm.
