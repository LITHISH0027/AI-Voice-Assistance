"""Answer a general question with the local model, briefly enough to be listened to."""

from __future__ import annotations

import re

from src.llm.client import LLMError, chat
from src.llm.interpreter import contains_secret

SYSTEM_PROMPT = (
    "You are Thor, a voice assistant running offline. Your answer is read aloud, so "
    "reply in at most two short sentences of plain spoken English. No markdown, no "
    "lists, no headings. You have no internet access and no live data. You cannot "
    "perform actions, so never claim to have done anything. If you are not sure, say "
    "so instead of guessing."
)

# A small model will happily invent these, so they are answered without it.
_LIVE_DATA = (
    (r"\bweather\s+(?:today|tonight|tomorrow|now|like|in\b|forecast)|\bwhat(?:'s| is) the (?:weather|temperature outside)|\bwill it rain\b", "weather"),
    (r"\b(?:latest|today'?s|current|breaking)\s+news\b|\bnews today\b", "news"),
    (r"\bstock price\b|\bshare price\b|\bexchange rate\b|\bprice of bitcoin\b", "market data"),
    (r"\bwhat time is it\b|\bwhat(?:'s| is) (?:the time|the date|today'?s date)\b|\bwhat day is (?:it|today)\b", "clock"),
)


class AnswerError(Exception):
    pass


def answer(question: str) -> str:
    for pattern, kind in _LIVE_DATA:
        if re.search(pattern, question, re.IGNORECASE):
            return f"I do not have a {kind} tool configured, so I cannot tell you that."
    if contains_secret(question):
        return "That looks like it contains a password or card number, so I will not process it."
    try:
        reply = chat(SYSTEM_PROMPT, question, max_tokens=150)
    except LLMError as exc:
        raise AnswerError(str(exc)) from exc
    return re.sub(r"\s+", " ", re.sub(r"[*#`_]+", "", reply)).strip()
