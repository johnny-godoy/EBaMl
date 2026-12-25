"""A small client for the LLM that the suites use as a reader, with a cache of the replies.

The cache holds each reply under the hash of its request, so a run that stops can go on, and a second run costs
nothing. Git ignores it. The models are the free ones of OpenRouter, named with their version, because the free router
picks another model for each request.
"""

import hashlib
import itertools
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import attrs
import httpx2
import msgspec

from benchmark.comparison.jobs import RAW_DIR
from ebaml import LLMReplyError, LLMRequestError

# the model that writes the texts of every tool
WRITER = "nvidia/nemotron-3.5-super-vl:free"
# another model reads the texts, so that no model grades its own words
READER = "nvidia/nemotron-3.5-lightning:free"
BASE_URL = "https://openrouter.ai/api/v1"
# A model that reasons can spend a small limit before it writes a word, and that is no failure of its answer. So a
# reply that ends at the first limit gets a second request with the larger one.
TOKEN_LIMITS = (8000, 32000)
ATTEMPTS = 6
FIRST_WAIT_SECONDS = 8
TIMEOUT_SECONDS = 900
# the free models of OpenRouter share one limit for each minute, so the requests start one after another
SECONDS_BETWEEN_REQUESTS = 3.2
CACHE_DIR = RAW_DIR / "replies"
# how ``chat_loop`` of ``baml_src/mcp_agent.baml`` starts the report of a turn that ended with an error
FAILED_TURN = "This turn failed:"
ROOT = Path(__file__).resolve().parents[2]

type Message = Mapping[str, str]

_gate = threading.Lock()


class NoReplyError(RuntimeError):
    """The provider gave no text after every attempt."""


class OutOfTokensError(RuntimeError):
    """The model reached the largest token limit before it finished its reply."""


def _wait_for_turn() -> None:
    with _gate:
        time.sleep(SECONDS_BETWEEN_REQUESTS)


@attrs.frozen
class _Message:
    content: str | None = None


@attrs.frozen
class _Choice:
    """One reply of the provider: its text, and why it ended."""

    message: _Message = _Message()
    finish_reason: str | None = None


@attrs.frozen
class _Completion:
    # a provider that fails can answer with status 200 and an error in place of the choices
    choices: list[_Choice] = attrs.field(factory=list)


def _send(model: str, messages: Sequence[Message], temperature: float, max_tokens: int) -> _Choice:
    """Send one request to the provider.

    Returns
    -------
    _Choice
        The first reply. It is empty if the provider gives none.

    """
    response = httpx2.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json={
            "model": model,
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return next(iter(msgspec.json.decode(response.content, type=_Completion).choices), _Choice())


def ask(model: str, messages: Sequence[Message], *, temperature: float = 0.0, repeat: int = 0) -> str:
    """Send a conversation, or read its reply from the cache.

    Parameters
    ----------
    model: str
        The model at OpenRouter.
    messages: Sequence[Message]
        The conversation in the format of OpenAI.
    temperature: float
        The sampling temperature.
    repeat: int
        A number that gives equal requests different entries in the cache.

    Returns
    -------
    str
        The text of the reply.

    Raises
    ------
    NoReplyError
        If each attempt fails or gives an empty text.
    OutOfTokensError
        If the reply does not fit in the largest of ``TOKEN_LIMITS``.

    """
    key = hashlib.sha256(msgspec.json.encode([model, list(messages), temperature, repeat])).hexdigest()
    path = CACHE_DIR / f"{key}.txt"
    if path.exists():
        return path.read_text()
    limits = list(TOKEN_LIMITS)
    for attempt in range(ATTEMPTS):
        _wait_for_turn()
        try:
            reply = _send(model, messages, temperature, limits[0])
        except (httpx2.HTTPError, msgspec.DecodeError):
            time.sleep(FIRST_WAIT_SECONDS * 2**attempt)
            continue
        if reply.finish_reason == "length":
            limits.pop(0)
            if not limits:
                raise OutOfTokensError(model)
            continue
        if reply.message.content:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(reply.message.content)
            return reply.message.content
    raise NoReplyError(model)


def answered(printed: str) -> str:
    """Reject the output of a chat in which a turn failed.

    ``ebaml-chat`` prints the error of a turn and goes on, so a rate limit of the provider ends with the exit code 0.
    Such an output holds no answer, and a suite that scores it counts the outage as a wrong answer.

    Parameters
    ----------
    printed: str
        What the chat printed.

    Returns
    -------
    str
        The same text.

    Raises
    ------
    NoReplyError
        If a turn failed.

    """
    _, failed, error = printed.partition(FAILED_TURN)
    if failed:
        raise NoReplyError(error[:200])
    return printed


def fingerprint(sources: Sequence[Path]) -> str:
    """Name the current version of the code that makes a text.

    Parameters
    ----------
    sources: Sequence[Path]
        The files, and the directories whose Python and BAML files count.

    Returns
    -------
    str
        A short hash of the files.

    """
    files = itertools.chain.from_iterable(
        [source] if source.is_file() else sorted(source.rglob("*.py")) + sorted(source.rglob("*.baml"))
        for source in sources
    )
    return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()[:12]


def cached_text(name: str, make: Callable[[], str], *, sources: Sequence[Path] = ()) -> str:
    """Make a text whose requests do not pass ``ask``, such as a description of EBaMl, and keep it in a file.

    Parameters
    ----------
    name: str
        The name of the file in the cache.
    make: Callable[[], str]
        The function that sends the requests.
    sources: Sequence[Path]
        The files and directories of the prompts and the code that make the text. A change of one of them makes the
        text again, so that no run scores the words of an earlier version.

    Returns
    -------
    str
        The text.

    Raises
    ------
    NoReplyError
        If each attempt fails.

    """
    path = CACHE_DIR / (f"{name}-{fingerprint(sources)}.txt" if sources else f"{name}.txt")
    if path.exists():
        return path.read_text()
    for attempt in range(ATTEMPTS):
        _wait_for_turn()
        try:
            text = make()
        except (LLMRequestError, LLMReplyError, NoReplyError):
            time.sleep(FIRST_WAIT_SECONDS * 2**attempt)
            continue
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return text
    raise NoReplyError(name)
