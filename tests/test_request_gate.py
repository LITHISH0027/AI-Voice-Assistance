"""The transcription gate: what gets sent, what is refused, and how failures
stop further requests instead of being retried."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from src.openai_errors import Failure, classify
from src.speech.request_gate import TranscriptionGate
from src.speech.stt import (
    QuotaExhaustedError,
    RateLimitedError,
    Transcript,
    TranscriptionError,
    _classify,
)

RATE = 16_000


def utterance(seconds: float = 1.0, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.1, int(RATE * seconds)).astype(np.float32)


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def logs():
    return []


@pytest.fixture
def gate(clock, logs):
    return TranscriptionGate(clock=clock, log=logs.append)


def ok(_audio):
    return Transcript("open notepad")


# ------------------------------------------------------------- what is sent


def test_each_request_is_counted_and_logged_with_its_reason(gate, logs):
    gate.submit(utterance(seed=1), "voice detected (peak 0.090)", ok)
    gate.submit(utterance(seed=2), "voice detected (peak 0.120)", ok)
    assert gate.requests_sent == 2
    assert "[whisper #1]" in logs[0] and "voice detected (peak 0.090)" in logs[0]
    assert "[whisper #2]" in logs[1] and "voice detected (peak 0.120)" in logs[1]


@pytest.mark.parametrize("audio", [np.zeros(0, dtype=np.float32), utterance(0.1)])
def test_empty_or_very_short_audio_is_never_sent(gate, logs, audio):
    calls = []
    assert gate.submit(audio, "test", lambda a: calls.append(a)) is None
    assert not calls and gate.requests_sent == 0
    assert "not sent" in logs[-1]


def test_the_same_audio_is_not_sent_twice(gate, logs):
    audio = utterance(seed=3)
    calls = []
    gate.submit(audio, "first", lambda a: calls.append(a) or Transcript("x"))
    gate.submit(audio.copy(), "again", lambda a: calls.append(a) or Transcript("x"))
    assert len(calls) == 1
    assert "duplicate" in logs[-1]


def test_only_one_request_is_in_flight_at_a_time(gate, logs):
    release = threading.Event()
    entered = threading.Event()

    def slow(_audio):
        entered.set()
        release.wait(5)
        return Transcript("x")

    worker = threading.Thread(target=gate.submit, args=(utterance(seed=4), "first", slow))
    worker.start()
    entered.wait(5)
    second = gate.submit(utterance(seed=5), "second", ok)
    release.set()
    worker.join(5)
    assert second is None
    assert gate.requests_sent == 1
    assert any("already in flight" in line for line in logs)


# ---------------------------------------------------------- quota exhausted


def test_exhausted_account_pauses_instead_of_retrying(gate, clock, logs):
    calls = []

    def no_credits(audio):
        calls.append(audio)
        raise QuotaExhaustedError("no credits")

    with pytest.raises(QuotaExhaustedError):
        gate.submit(utterance(seed=6), "first", no_credits)
    for seed in range(7, 17):
        clock.now += 5
        assert gate.submit(utterance(seed=seed), "more speech", no_credits) is None
    assert len(calls) == 1, "every later utterance must be dropped while the account is empty"
    assert "no credits" in logs[-1]


def test_exhausted_account_is_rechecked_once_after_the_pause(gate, clock):
    calls = []

    def no_credits(audio):
        calls.append(audio)
        raise QuotaExhaustedError("no credits")

    with pytest.raises(QuotaExhaustedError):
        gate.submit(utterance(seed=20), "first", no_credits)
    clock.now += gate.quota_recheck_s + 1
    assert gate.submit(utterance(seed=21), "after credits added", ok).text == "open notepad"
    assert len(calls) == 1


# ------------------------------------------------------------- rate limits


def test_rate_limit_backs_off_exponentially(gate, clock, logs):
    def limited(_audio):
        raise RateLimitedError("slow down")

    delays = []
    for seed in range(30, 34):
        with pytest.raises(TranscriptionError):
            gate.submit(utterance(seed=seed), "speech", limited)
        delays.append(gate._cooldown_until - clock.now)
        clock.now = gate._cooldown_until + 0.01
    assert delays == [2.0, 4.0, 8.0, 16.0]


def test_backoff_is_capped(clock, logs):
    gate = TranscriptionGate(clock=clock, log=logs.append, max_backoff_s=10.0)

    def limited(_audio):
        raise RateLimitedError("slow down")

    for seed in range(40, 48):
        with pytest.raises(TranscriptionError):
            gate.submit(utterance(seed=seed), "speech", limited)
        clock.now = gate._cooldown_until + 0.01
    assert gate._cooldown_until - clock.now <= 10.0


def test_speech_during_the_cooldown_is_dropped_not_retried(gate, clock, logs):
    calls = []

    def limited(audio):
        calls.append(audio)
        raise RateLimitedError("slow down")

    with pytest.raises(TranscriptionError):
        gate.submit(utterance(seed=50), "first", limited)
    clock.now += 1.0  # still inside the 2 s cooldown
    assert gate.submit(utterance(seed=51), "second", limited) is None
    assert len(calls) == 1
    assert "backing off" in logs[-1]


def test_retry_after_is_honoured(gate, clock):
    def limited(_audio):
        raise RateLimitedError("slow down", retry_after=20.0)

    with pytest.raises(TranscriptionError):
        gate.submit(utterance(seed=60), "speech", limited)
    assert gate._cooldown_until - clock.now == pytest.approx(20.0)


def test_success_resets_the_backoff(gate, clock):
    def limited(_audio):
        raise RateLimitedError("slow down")

    for seed in (70, 71):
        with pytest.raises(TranscriptionError):
            gate.submit(utterance(seed=seed), "speech", limited)
        clock.now = gate._cooldown_until + 0.01
    gate.submit(utterance(seed=72), "speech", ok)
    with pytest.raises(TranscriptionError):
        gate.submit(utterance(seed=73), "speech", limited)
    assert gate._cooldown_until - clock.now == pytest.approx(2.0)


def test_network_failures_also_back_off(gate, clock):
    def offline(_audio):
        raise TranscriptionError("could not reach the service")

    with pytest.raises(TranscriptionError):
        gate.submit(utterance(seed=80), "speech", offline)
    assert gate.submit(utterance(seed=81), "speech", ok) is None


# ---------------------------------------------------- telling 429s apart


def _api_error(status, code=None, error_type=None, retry_after=None):
    return SimpleNamespace(
        status_code=status,
        code=code,
        body={"type": error_type, "code": code},
        response=SimpleNamespace(headers={"retry-after": retry_after} if retry_after else {}),
    )


def test_no_credits_is_not_called_a_rate_limit():
    """The exact error the account returns: HTTP 429 with insufficient_quota."""
    error = _api_error(429, code="credit_balance_exhausted", error_type="insufficient_quota")
    assert classify(error) == (Failure.QUOTA, None)
    wrapped = _classify(error)
    assert isinstance(wrapped, QuotaExhaustedError)
    assert "no credits" in str(wrapped)
    assert "rate limit" not in str(wrapped).lower()


def test_a_genuine_rate_limit_carries_retry_after():
    error = _api_error(429, code="rate_limit_exceeded", error_type="requests", retry_after="7")
    assert classify(error) == (Failure.RATE_LIMIT, 7.0)
    wrapped = _classify(error)
    assert isinstance(wrapped, RateLimitedError)
    assert wrapped.retry_after == 7.0


def test_rejected_key_is_classified():
    assert classify(_api_error(401))[0] is Failure.AUTH
