"""A small client for the LLM that the suites use as a reader, with a cache of the replies.

The cache holds each reply under the hash of its request, so a run that stops can go on, and a second run costs
nothing. Git ignores it. The models are the free ones of OpenRouter, named with their version, because the free router
picks another model for each request.
"""

import hashlib
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import attrs
import httpx2
import msgspec

from benchmark.comparison.authorization import Permission
from benchmark.comparison.cases import case_key
from benchmark.comparison.evidence import Evidence
from benchmark.comparison.jobs import RAW_DIR
from benchmark.comparison.plans import FREE
from benchmark.comparison.provenance import fingerprint
from benchmark.comparison.replies import Row
from ebaml import LLMReplyError, LLMRequestError

# the model that writes the texts of every tool
WRITER = "nvidia/nemotron-3.5-super-vl:free"
# another model reads the texts, so that no model grades its own words
READER = "nvidia/nemotron-3.5-lightning:free"
# the paid versions of the same models, for a suite that needs more requests than the free ones allow for each day
PAID_WRITER = "nvidia/nemotron-3.5-super-vl"
PAID_READER = "nvidia/nemotron-3.5-lightning"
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

type Message = Mapping[str, str]

_gate = threading.Lock()
# the replies of the current run; begin_run replaces it before the threads start
_evidence = Evidence()
_permission = Permission()


class NoReplyError(RuntimeError):
    """The provider gave no text after every attempt."""


class OutOfTokensError(RuntimeError):
    """The model reached the largest token limit before it finished its reply."""


def _wait_for_turn(model: str) -> None:
    # a paid model has no such limit
    if model.endswith(FREE):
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
class _Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@attrs.frozen
class _Completion:
    # a provider that fails can answer with status 200 and an error in place of the choices
    choices: list[_Choice] = attrs.field(factory=list)
    model: str = ""
    provider: str = ""
    usage: _Usage | None = None


def _send(model: str, messages: Sequence[Message], temperature: float, max_tokens: int) -> _Choice:
    """Send one request to the provider.

    Returns
    -------
    _Choice
        The first reply. It is empty if the provider gives none.

    """
    # one provider for the whole run, because two providers can serve different compressions of a model
    provider = _permission.provider(model)
    routing = {"provider": {"only": [provider], "allow_fallbacks": False}} if provider else {}
    response = httpx2.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json={
            "model": model,
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            **routing,
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    completion = msgspec.json.decode(response.content, type=_Completion)
    _evidence.served[f"{completion.model} @ {completion.provider or 'unnamed provider'}"] += 1
    usage = completion.usage or _Usage()
    count_tokens(model, usage.prompt_tokens, usage.completion_tokens)
    return next(iter(completion.choices), _Choice())


def count_tokens(model: str, prompt_tokens: int, reply_tokens: int) -> None:
    """Count the tokens of a new reply, so that the log of a rehearsal tells what a run costs.

    Parameters
    ----------
    model: str
        The model.
    prompt_tokens: int
        The tokens of the prompt.
    reply_tokens: int
        The tokens of the reply, with the hidden ones of a model that reasons.

    """
    _evidence.tokens[f"{model} input"] += prompt_tokens
    _evidence.tokens[f"{model} output"] += reply_tokens


def begin_run(evidence: Evidence, permission: Permission | None = None) -> None:
    """Collect each reply from now on in ``evidence``, or read each reply from it in a replay.

    Parameters
    ----------
    evidence: Evidence
        The replies of the run.
    permission: Permission | None
        The models that may cost money. The default allows free models only.

    """
    global _evidence, _permission  # ruff: ignore[global-statement] -- the threads of a suite share the run, as they share the gate
    _evidence = evidence
    _permission = permission or Permission()


def show_case(dataset: str, row: Row) -> None:
    """Note that the LLM answers about a row, so that no plan uses the row as a held-out case again.

    Parameters
    ----------
    dataset: str
        The dataset.
    row: Row
        The row.

    """
    _evidence.cases.add(case_key(dataset, row))


def run_replies() -> dict[str, str | None]:
    """Give the replies that the current run used.

    Returns
    -------
    dict[str, str | None]
        The replies by their key.

    """
    return _evidence.replies


def ask(
    model: str,
    messages: Sequence[Message],
    *,
    temperature: float = 0.0,
    repeat: int = 0,
    token_limits: Sequence[int] = TOKEN_LIMITS,
) -> str:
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
    token_limits: Sequence[int]
        The token limit of the first request, and of the next one after a reply that does not fit. One large limit
        saves the price of the first request for a task that needs long reasoning.

    Returns
    -------
    str
        The text of the reply. A model that costs money raises an ``UnplannedCostError`` if no plan names it.

    Raises
    ------
    NoReplyError
        If each attempt fails or gives an empty text.
    OutOfTokensError
        If the reply does not fit in the largest of ``token_limits``.

    """
    key = hashlib.sha256(msgspec.json.encode([model, list(messages), temperature, repeat])).hexdigest()
    if _evidence.replay:
        reply_text = _evidence.saved(key)
        if reply_text is None:
            raise OutOfTokensError(model)
        return reply_text
    path = CACHE_DIR / f"{key}.txt"
    if path.exists():
        return _keep(key, path.read_text())
    unfinished = CACHE_DIR / f"{key}.unfinished"
    if unfinished.exists():
        # a second try of a reply that did not fit would be a second chance
        _evidence.replies[key] = None
        raise OutOfTokensError(model)
    _permission.check(model)
    limits = list(token_limits)
    for attempt in range(ATTEMPTS):
        _wait_for_turn(model)
        try:
            reply = _send(model, messages, temperature, limits[0])
        except (httpx2.HTTPError, msgspec.DecodeError):
            time.sleep(FIRST_WAIT_SECONDS * 2**attempt)
            continue
        if reply.finish_reason == "length":
            limits.pop(0)
            if not limits:
                _evidence.replies[key] = None
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                unfinished.touch()
                raise OutOfTokensError(model)
            continue
        if reply.message.content:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(reply.message.content)
            return _keep(key, reply.message.content)
    raise NoReplyError(model)


def _keep(key: str, text: str) -> str:
    _evidence.replies[key] = text
    return text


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


def cached_text(name: str, make: Callable[[], str], *, model: str, sources: Sequence[Path] = ()) -> str:
    """Make a text whose requests do not pass ``ask``, such as a description of EBaMl, and keep it in a file.

    Parameters
    ----------
    name: str
        The name of the file in the cache.
    make: Callable[[], str]
        The function that sends the requests.
    model: str
        The model that writes the text. Another model writes another text, so each one has its own file.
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
    if _evidence.replay:
        return _evidence.saved(name) or ""
    version = f"-{fingerprint(sources)}" if sources else ""
    path = CACHE_DIR / f"{name}-{model.replace('/', '-').replace(':', '-')}{version}.txt"
    if path.exists():
        return _keep(name, path.read_text())
    _permission.check(model)
    for attempt in range(ATTEMPTS):
        _wait_for_turn(model)
        try:
            text = make()
        except (LLMRequestError, LLMReplyError, NoReplyError):
            time.sleep(FIRST_WAIT_SECONDS * 2**attempt)
            continue
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return _keep(name, text)
    raise NoReplyError(name)
