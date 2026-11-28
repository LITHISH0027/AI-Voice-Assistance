"""Turn recognized speech text into a structured browser command."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from src.browser.websites import SITES, Site, find_site, is_chrome_only, resolve

# Verbs that introduce prompt text. "type"/"enter"/"write"/"paste" mean the user
# dictated the exact wording, so it is used verbatim; the rest are questions that
# may be tidied into a clearer prompt.
_VERBATIM_VERBS = frozenset({"type", "enter", "write", "paste", "input", "put", "send", "submit"})
_PROMPT_VERBS = _VERBATIM_VERBS | {"ask", "search for", "say", "tell", "prompt", "query"}
# Only these ask for the prompt to be sent. The others just put it in the box.
_SUBMIT_VERBS = frozenset({"ask", "tell", "send", "submit", "search for", "query"})

_CONNECTOR = re.compile(
    r"(?:^|\s+and\s+|\s*,\s*|\s+then\s+|\s+)"
    r"(?P<verb>" + "|".join(sorted(map(re.escape, _PROMPT_VERBS), key=len, reverse=True)) + r")"
    r"(?!\w)"
    r"(?:\s+(?:it|this|the|a|my)\b)?"
    r"(?:\s+(?:prompt|question|message|text|following)\b)*"
    r"\s*:?\s*",
    re.IGNORECASE,
)

_LEAD_IN = re.compile(
    r"^\s*(?:(?:hey|ok|okay|hi)\s+\w+[,\s]+)?"
    r"(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|i\s+want\s+to\s+)*"
    r"(?:open\s+up|open|go\s+to|navigate\s+to|launch|start|bring\s+up|visit|take\s+me\s+to|pull\s+up|show\s+me)?"
    r"\s*",
    re.IGNORECASE,
)

_QUESTION_WORDS = (
    "what", "why", "how", "when", "where", "who", "which", "whose",
    "is", "are", "was", "were", "can", "could", "does", "do", "did",
    "should", "would", "will", "has", "have",
)

_CLARIFIER = "Please include the latest available figures, the date of the information, and the source."
# The request for dates and sources only makes sense for facts that change.
_TIME_SENSITIVE = re.compile(
    r"\b(?:current(?:ly)?|latest|today|right now|recent(?:ly)?|this (?:week|month|year)|price|rate)\b", re.IGNORECASE
)


class Action(str, Enum):
    OPEN_BROWSER = "open_browser"
    NAVIGATE = "navigate"
    TYPE_PROMPT = "type_prompt"
    CLARIFY = "clarify"


@dataclass(frozen=True)
class BrowserCommand:
    action: Action
    site: Site | None = None
    prompt: str = ""
    verbatim: bool = False
    reason: str = ""
    candidates: tuple[Site, ...] = field(default_factory=tuple)
    submit: bool = False
    ignored: str = ""  # words heard after the site name that nothing acts on


_SITE = r"(?P<site>" + "|".join(
    re.escape(a) for a in sorted({a for s in SITES for a in s.aliases}, key=len, reverse=True)
) + r")(?!\w)"
_ANY_SITE = _SITE.replace("?P<site>", "?:")
_VERB = r"(?P<verb>ask|tell|enter|type|write|paste|input|put|send|submit|search\s+for|query|say)(?!\w)"
_NOUN = r"(?:(?:this|that|the|a|my|following)\s+)*(?:prompt|question|message|text|problem|query)s?(?!\w)"
# Whisper punctuates freely, so separators allow commas, colons, and full stops.
_SEP = r"[\s,:.;-]*"
_POLITE = re.compile(
    r"^(?:(?:hey|okay|ok|please|can you|could you|would you|will you|i want you to|i want to)[\s,]+)+",
    re.IGNORECASE,
)
# Whisper adds stray commas and articles: "Open the ChatGPT and, explain ..."
_OPEN_SITE = re.compile(
    r"^(?:(?:open(?:\s+up)?|go\s+to|launch|visit|in|on)\s+(?:the\s+)?)" + _SITE + _SEP
    + r"(?:(?:and|then|to)(?!\w)" + _SEP + r")*",
    re.IGNORECASE,
)


# "Open ChatGPT and explain Redis" or "ChatGPT, explain Redis": an instruction with no
# ask/type verb. It is typed but not sent, because sending was not asked for.
_BARE_INSTRUCTION = r"(?P<rest>(?:explain|describe|compare|summari[sz]e)\b.+)$"
_FILLER = re.compile(
    r"\b(?:please|for me|now|again|web ?site|site|page|app|homepage|dot com|com|in chrome|on chrome|"
    r"in the browser|in a new tab|thank you|thanks|and|then)\b",
    re.IGNORECASE,
)


def _match(pattern: str, text: str):
    return re.match(pattern, text, re.IGNORECASE | re.DOTALL)


# Words that make a trailing "to Gemini" part of the question itself.
_RELATES = re.compile(
    r"\b(?:compar\w*|differen\w*|similar|switch\w*|migrat\w*|alternative|connect\w*|talk\w*|log\w*|sign\w*|"
    r"add\w*|upload\w*|send\w*|access\w*|integrat\w*|relat\w*)\b",
    re.IGNORECASE,
)
_SIMPLE_QUESTION = re.compile(
    r"^(?:(?:what|who)\s+(?:(?:is|are)(?:\s+\S+){1,4}|(?:\S+\s+){1,4}(?:is|are))"
    r"|(?:explain|describe)(?!\s+how\b)(?:\s+\S+){1,4})$",
    re.IGNORECASE,
)


def _drop_destination(prompt: str, site: Site) -> str:
    """Remove a repeated "to Gemini" after a prompt already aimed at Gemini.

    Only when it is clearly redundant (set off by a comma, or after a plain
    "what is X" / "explain X"); otherwise the words are kept for the user to see.
    """
    names = "|".join(re.escape(a) for a in sorted(site.aliases, key=len, reverse=True))
    found = re.search(rf"(?P<comma>,)?\s*\b(?:to|on|in|into)\s+(?:{names})\s*(?P<mark>\?)?$", prompt, re.IGNORECASE)
    if not found:
        return prompt
    rest = prompt[: found.start()].rstrip(" ,.;:")
    if not rest or _RELATES.search(rest) or find_site(rest)[0]:
        return prompt
    if not (found["comma"] or _SIMPLE_QUESTION.match(rest)):
        return prompt
    return rest + (found["mark"] or "")


# "what kind of database Redis is" must not become "what is kind of database Redis".
_KEEP_ORDER = frozenset(
    "is are was were does do did it he she they we you i this that when if how why which happens used "
    "time kind type sort year day color colour version language part".split()
)


def _question_order(prompt: str) -> str:
    """After "ask", turn "what Redis is" into the question "what is Redis"."""
    found = re.match(r"^(what|who)\s+(.+?)\s+(is|are)(\??)$", prompt, re.IGNORECASE)
    if not found:
        return prompt
    word, subject, be, mark = found.groups()
    parts = subject.lower().split()
    if len(parts) > 6 or _KEEP_ORDER.intersection(parts):
        return prompt
    return f"{word} {be} {subject}{mark}"


def prompt_request(spoken: str) -> tuple[Site, str, str, bool] | None:
    """Recognise a request to put text into a named site.

    Returns (site, verb, prompt, submit), with an empty prompt when the request
    is clear but no text came with it, or None when this is not such a request.
    """
    text = _POLITE.sub("", (spoken or "").strip()).rstrip(".!").strip()
    opened = _OPEN_SITE.match(text)
    bare = _match(_SITE + _SEP + _BARE_INSTRUCTION, text)
    if opened:
        found = _match(_VERB + r"(?P<rest>.*)$", text[opened.end():])
        if not found:
            instruction = _match(_BARE_INSTRUCTION, text[opened.end():])
            sites = resolve(opened["site"])
            if instruction and len(sites) == 1:
                return sites[0], "instruction", instruction["rest"].strip(), False
            return None
        name, verb = opened["site"], found["verb"]
        # Drop words that point back at the site rather than belonging to the prompt.
        rest = re.sub(
            r"^" + _SEP + r"(?:(?:it|them|there)(?!\w)|" + _NOUN + r")?" + _SEP
            + r"(?:(?:in|into|to)\s+(?:it(?!\w)|there(?!\w)|" + _ANY_SITE + r"))?",
            "", found["rest"], flags=re.IGNORECASE,
        )
    elif bare and len(resolve(bare["site"])) == 1:
        return resolve(bare["site"])[0], "instruction", bare["rest"].strip(), False
    else:
        name, verb, rest = _verb_first(text)
        if name is None:
            return None

    sites = resolve(name)
    if len(sites) != 1:
        return None
    verb = re.sub(r"\s+", " ", verb.lower())
    prompt = re.sub(r"^" + _SEP, "", rest).strip()
    submit = verb in _SUBMIT_VERBS
    trailing = re.search(r"[\s,]+(?:and|then)\s+(?:send|submit)(?:\s+it)?$", prompt, re.IGNORECASE)
    if trailing:
        prompt, submit = prompt[: trailing.start()], True
    if verb in ("ask", "tell"):
        # "ask it to explain", "tell me what ..." are addressed words, not the prompt.
        prompt = re.sub(r"^(?:to|me)\s+", "", prompt, flags=re.IGNORECASE)
    if verb == "write" and re.match(r"(?:a|an|me)\s", prompt, re.IGNORECASE):
        prompt = f"write {prompt}"  # "write a poem" is the request itself
    prompt = prompt.strip().strip('"“”').strip()
    if re.fullmatch(r"(?:it|this|that|" + _NOUN + r")?", prompt, re.IGNORECASE):
        prompt = ""
    return sites[0], verb, prompt, submit


def _verb_first(text: str):
    """'Enter this prompt in ChatGPT: ...', 'Ask ChatGPT ...', 'Type ... into ChatGPT'."""
    # "write an essay on Claude" is about Claude, not addressed to it.
    about = ("write", "tell", "say")
    for pattern, skip in (
        (r"(?P<verb>ask|tell)\s+" + _SITE + r"(?P<rest>.*)$", ()),
        (_VERB + r"\s+(?:(?:" + _NOUN + r"|it|this|that)\s+)?(?:to|into|in)\s+" + _SITE + r"(?P<rest>.*)$", ()),
        (_VERB + r"\s+(?:(?:" + _NOUN + r"|it|this|that)\s+)?on\s+" + _SITE + r"(?P<rest>.*)$", ()),
        # "enter the prompt, ChatGPT": the site is named but no text was given.
        (_VERB + r"\s+(?:" + _NOUN + r"|it|this)" + _SEP + _SITE + r"(?P<rest>)\??$", ()),
        (_VERB + r"\s+(?P<rest>.+?)\s+(?:to|into|in)\s+" + _SITE + r"\??$", ()),
        (_VERB + r"\s+(?P<rest>.+?)\s+on\s+" + _SITE + r"\??$", about),
    ):
        found = _match(pattern, text)
        if found and found["verb"].lower() not in skip:
            return found["site"], found["verb"], found["rest"]
    return None, None, None


def parse(text: str, refine_prompts: bool = True) -> BrowserCommand:
    spoken = (text or "").strip().rstrip(".!")
    if not spoken:
        return BrowserCommand(Action.CLARIFY, reason="I did not catch a command.")

    request = prompt_request(spoken)
    if request:
        site, verb, prompt, submit = request
        if not prompt:
            return BrowserCommand(
                Action.CLARIFY,
                site=site,
                reason=(
                    "I heard a request to type something, but no text followed. "
                    f"What should I enter in {site.name}? Say, for example: ask {site.name} to explain Redis."
                ),
            )
        # "type", "enter", "send" and the like dictate exact text: leave it alone.
        verbatim = verb in _VERBATIM_VERBS or verb == "say"
        if not verbatim:
            prompt = _drop_destination(prompt, site)
            if refine_prompts:
                if verb in ("ask", "tell"):
                    prompt = _question_order(prompt)
                prompt = refine(prompt)
        return BrowserCommand(Action.TYPE_PROMPT, site=site, prompt=prompt, verbatim=verbatim, submit=submit)

    head, verb, tail = _split(spoken)
    wants_prompt = bool(verb)

    if wants_prompt and not head.strip():
        # The verb came first, as in "ask Gemini what is inflation": the site name
        # is inside the remainder, and the prompt is whatever follows it.
        matches, _, end = find_site(tail)
        if not matches:
            return BrowserCommand(Action.CLARIFY, reason="Which website should I type that into?")
        head, tail = tail[:end], tail[end:]

    site_phrase = _LEAD_IN.sub("", head, count=1).strip()
    raw_prompt = tail

    if wants_prompt and not raw_prompt.strip():
        return BrowserCommand(Action.CLARIFY, reason="I heard a request to type something, but no text followed.")

    if not site_phrase or is_chrome_only(site_phrase):
        if wants_prompt:
            return BrowserCommand(
                Action.CLARIFY,
                reason="Which website should I type that into?",
            )
        return BrowserCommand(Action.OPEN_BROWSER)

    matches = resolve(site_phrase)
    if not matches:
        return BrowserCommand(
            Action.CLARIFY,
            reason=f"I do not have a configured website for '{site_phrase}'.",
        )
    if len(matches) > 1:
        names = " or ".join(s.name for s in matches)
        return BrowserCommand(
            Action.CLARIFY,
            reason=f"Did you mean {names}?",
            candidates=matches,
        )

    site = matches[0]
    if not wants_prompt:
        _, _, end = find_site(site_phrase)
        leftover = " ".join(_FILLER.sub(" ", site_phrase[end:]).split()).strip(" ,.:;?!-")
        return BrowserCommand(Action.NAVIGATE, site=site, ignored=leftover)

    verbatim = verb.lower() in _VERBATIM_VERBS
    prompt = raw_prompt.strip().strip('"“”')
    if not verbatim and refine_prompts:
        prompt = refine(prompt)
    return BrowserCommand(
        Action.TYPE_PROMPT, site=site, prompt=prompt, verbatim=verbatim, submit=verb.lower() in _SUBMIT_VERBS
    )


def _split(spoken: str) -> tuple[str, str, str]:
    """Split a command into (text before the prompt verb, the verb, the prompt text)."""
    fallback: tuple[str, str, str] | None = None
    for match in _CONNECTOR.finditer(spoken):
        parts = (spoken[: match.start()], match.group("verb"), spoken[match.end():])
        if _LEAD_IN.sub("", parts[0], count=1).strip():
            return parts
        fallback = fallback or parts  # verb with no site before it
    return fallback or (spoken, "", "")


def refine(prompt: str) -> str:
    """Tidy a dictated question without changing its meaning or adding facts."""
    text = re.sub(r"\s+", " ", prompt).strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    question = text.lower().startswith(_QUESTION_WORDS)
    if not text.endswith(("?", ".", "!")):
        text += "?" if question else "."
    if text.endswith("?") and _TIME_SENSITIVE.search(text):
        return f"{text} {_CLARIFIER}"
    return text
