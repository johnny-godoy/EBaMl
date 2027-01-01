"""Keep the replies of the LLM behind a result, and make the result again from them.

An LLM answers differently each time, so a second run cannot prove the scores of a suite with an LLM. The replies
can, because the rest of the suite is code with fixed seeds. So each run saves the replies that it used in
``results/replies/``, and ``--replay`` makes the result again from that file with no request. CI does so and compares
the scores (``scripts/evidence/rerun.py``).

The replies show that a score follows from its texts. They cannot show that the LLM wrote the texts.
"""

from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import attrs
import msgspec

REPLIES_DIR = "replies"


class MissingReplyError(LookupError):
    """A replay needs a reply that the run did not save, so the result and its evidence do not belong together."""


@attrs.define
class Evidence:
    """The replies of one run.

    Attributes
    ----------
    replies: dict[str, str | None]
        The text of each reply that the run used, by its key. ``None`` is a request that ended at the token limit.
    source: Mapping[str, str | None]
        The saved replies, for a replay.
    replay: bool
        Whether to read each reply from ``source`` and send no request.
    served: Counter[str]
        The number of new replies of each model and provider, as the provider names them.
    tokens: Counter[str]
        The number of tokens of the new replies, for each model and for the input and the output.
    cases: set[str]
        The keys of the rows that the LLM answered about (``cases.py``).

    """

    replies: dict[str, str | None] = attrs.field(factory=dict)
    source: Mapping[str, str | None] = attrs.field(factory=dict)
    replay: bool = False
    served: Counter[str] = attrs.field(factory=Counter)
    tokens: Counter[str] = attrs.field(factory=Counter)
    cases: set[str] = attrs.field(factory=set)

    def saved(self, key: str) -> str | None:
        """Read a reply in a replay.

        Parameters
        ----------
        key: str
            The key of the reply.

        Returns
        -------
        str | None
            The text, or ``None`` for a request that ended at the token limit.

        Raises
        ------
        MissingReplyError
            If the run saved no such reply.

        """
        if key not in self.source:
            msg = f"The run saved no reply {key!r}. Run the suite again with real requests."
            raise MissingReplyError(msg)
        self.replies[key] = self.source[key]
        return self.source[key]


def replies_path(directory: Path, suite: str) -> Path:
    """Name the file with the replies of a suite.

    Parameters
    ----------
    directory: Path
        The directory of the results.
    suite: str
        The name of the suite.

    Returns
    -------
    Path
        The file.

    """
    return directory / REPLIES_DIR / f"{suite}.json"


def write_replies(path: Path, replies: dict[str, str | None]) -> None:
    """Save the replies of a run in a stable order.

    Parameters
    ----------
    path: Path
        The file.
    replies: dict[str, str | None]
        The replies by their key.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(msgspec.json.format(msgspec.json.encode(dict(sorted(replies.items()))), indent=1) + b"\n")


def read_replies(path: Path) -> dict[str, str | None]:
    """Read the replies of a run.

    Parameters
    ----------
    path: Path
        The file.

    Returns
    -------
    dict[str, str | None]
        The replies by their key.

    """
    return msgspec.json.decode(path.read_bytes(), type=dict[str, str | None])
