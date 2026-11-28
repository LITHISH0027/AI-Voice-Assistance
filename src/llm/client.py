"""Minimal client for the local Ollama chat API.

Only talks to an Ollama server that is already running on this machine. It never
starts a server, never pulls a model, and refuses remote endpoints and Ollama
"cloud" models, so prompts do not leave the computer.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"
UNAVAILABLE_MESSAGE = "The local AI model is unavailable right now."

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


class LLMError(Exception):
    pass


class LLMUnavailable(LLMError):
    """Server stopped, model missing, request timed out, or configuration refused."""


class LLMInvalidResponse(LLMError):
    """The model answered with something Thor cannot safely use."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


# No proxies and no redirects: a request to localhost must stay on localhost.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def _open(request: urllib.request.Request, timeout: float) -> bytes:
    with _OPENER.open(request, timeout=timeout) as response:
        return response.read()


def model_name() -> str:
    return os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_MODEL


def _endpoint() -> str:
    base = (os.getenv("OLLAMA_URL", "").strip() or DEFAULT_URL).rstrip("/")
    parts = urlsplit(base)
    if parts.scheme != "http" or parts.hostname not in _LOOPBACK:
        raise LLMUnavailable(f"{UNAVAILABLE_MESSAGE} OLLAMA_URL must point to this computer.")
    return f"{base}/api/chat"


def _number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


def chat(system: str, user: str, *, max_tokens: int, schema: dict | None = None) -> str:
    """One stateless exchange. No history is kept, so the context stays small."""
    model = model_name()
    if "cloud" in model.lower():
        raise LLMUnavailable(f"{UNAVAILABLE_MESSAGE} '{model}' is a cloud model; configure a local one.")
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": "5m",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user[:2000]},
        ],
        "options": {
            "num_ctx": int(_number("OLLAMA_NUM_CTX", 2048)),
            "num_predict": max_tokens,
            "temperature": 0 if schema else 0.3,
        },
    }
    if schema:
        payload["format"] = schema
    request = urllib.request.Request(
        _endpoint(),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        raw = _open(request, _number("OLLAMA_TIMEOUT", 120.0))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise LLMUnavailable(f"{UNAVAILABLE_MESSAGE} The model {model} is not installed.") from exc
        raise LLMUnavailable(f"{UNAVAILABLE_MESSAGE} Ollama returned error {exc.code}.") from exc
    except TimeoutError as exc:
        raise LLMUnavailable(f"{UNAVAILABLE_MESSAGE} It took too long to respond.") from exc
    except OSError as exc:  # connection refused, reset, or URLError
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise LLMUnavailable(f"{UNAVAILABLE_MESSAGE} It took too long to respond.") from exc
        raise LLMUnavailable(f"{UNAVAILABLE_MESSAGE} Is Ollama running?") from exc
    try:
        content = json.loads(raw)["message"]["content"]
    except (ValueError, KeyError, TypeError) as exc:
        raise LLMInvalidResponse("The local AI model sent a reply I could not read.") from exc
    if not isinstance(content, str) or not content.strip():
        raise LLMInvalidResponse("The local AI model sent an empty reply.")
    return content.strip()
