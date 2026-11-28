"""The single doorway every transcription request goes through.

It counts and logs each request with the reason it was sent, refuses audio
that is empty, too short, or a duplicate, allows one request in flight at a
time, and stops sending after failures instead of retrying:

- A rate limit or transient failure starts an exponential cooldown (honouring
  Retry-After). Speech heard during the cooldown is dropped, not queued, so
  nothing is ever retried in a loop.
- An exhausted account pauses transcription outright, because every request
  would fail the same way until credits are added. One request is allowed
  through every `quota_recheck_s` to notice when they have been.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Callable

import numpy as np

from src.speech.stt import QuotaExhaustedError, RateLimitedError, Transcript, TranscriptionError


class TranscriptionGate:
    def __init__(
        self,
        sample_rate: int = 16_000,
        min_audio_s: float = 0.3,
        dedupe_window_s: float = 10.0,
        base_backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
        quota_recheck_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ):
        self.sample_rate = sample_rate
        self.min_audio_s = min_audio_s
        self.dedupe_window_s = dedupe_window_s
        self.base_backoff_s = base_backoff_s
        self.max_backoff_s = max_backoff_s
        self.quota_recheck_s = quota_recheck_s
        self._clock = clock
        self._log = log
        self._in_flight = threading.Lock()

        self.requests_sent = 0
        self.skipped = 0
        self._consecutive_failures = 0
        self._cooldown_until = 0.0
        self._quota_paused_until: float | None = None
        self._last_digest: str | None = None
        self._last_digest_at = 0.0

    def submit(self, audio: np.ndarray, reason: str, send: Callable[[np.ndarray], Transcript]) -> Transcript | None:
        """Send one utterance, or return None and log why it was not sent.

        Errors from the request itself are re-raised once, after the cooldown or
        pause they trigger has been recorded.
        """
        now = self._clock()
        refusal = self._refusal(audio, now)
        if refusal:
            self.skipped += 1
            self._log(f"[whisper] not sent ({self.requests_sent} sent so far): {refusal}")
            return None

        if not self._in_flight.acquire(blocking=False):
            self.skipped += 1
            self._log(f"[whisper] not sent ({self.requests_sent} sent so far): a request is already in flight")
            return None
        try:
            self.requests_sent += 1
            self._last_digest, self._last_digest_at = self._digest(audio), now
            seconds = len(audio) / self.sample_rate
            self._log(f"[whisper #{self.requests_sent}] sending {seconds:.1f} s utterance: {reason}")
            try:
                transcript = send(audio)
            except QuotaExhaustedError:
                self._quota_paused_until = self._clock() + self.quota_recheck_s
                self._log(
                    f"[whisper #{self.requests_sent}] account has no credits; transcription paused, "
                    f"next check in {self.quota_recheck_s:.0f} s"
                )
                raise
            except TranscriptionError as exc:
                delay = self._start_cooldown(getattr(exc, "retry_after", None))
                kind = "rate limited" if isinstance(exc, RateLimitedError) else "failed"
                self._log(f"[whisper #{self.requests_sent}] {kind}; not sending again for {delay:.0f} s")
                raise TranscriptionError(f"{exc} I will wait {delay:.0f} seconds before trying again.") from exc
            self._consecutive_failures = 0
            self._cooldown_until = 0.0
            self._quota_paused_until = None
            return transcript
        finally:
            self._in_flight.release()

    def _refusal(self, audio: np.ndarray, now: float) -> str:
        if audio is None or len(audio) == 0:
            return "empty audio"
        seconds = len(audio) / self.sample_rate
        if seconds < self.min_audio_s:
            return f"audio too short ({seconds * 1000:.0f} ms, minimum {self.min_audio_s * 1000:.0f} ms)"
        if self._quota_paused_until is not None and now < self._quota_paused_until:
            return (
                f"paused because the OpenAI account has no credits "
                f"(next check in {self._quota_paused_until - now:.0f} s)"
            )
        if now < self._cooldown_until:
            return f"backing off after a failed request ({self._cooldown_until - now:.0f} s left)"
        if self._last_digest == self._digest(audio) and now - self._last_digest_at < self.dedupe_window_s:
            return "duplicate of the previous request"
        return ""

    def _start_cooldown(self, retry_after: float | None) -> float:
        self._consecutive_failures += 1
        delay = min(self.max_backoff_s, self.base_backoff_s * 2 ** (self._consecutive_failures - 1))
        if retry_after:
            delay = max(delay, min(retry_after, self.max_backoff_s))
        self._cooldown_until = self._clock() + delay
        return delay

    @staticmethod
    def _digest(audio: np.ndarray) -> str:
        return hashlib.sha1(np.ascontiguousarray(audio).tobytes()).hexdigest()
