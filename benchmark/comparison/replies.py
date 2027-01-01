"""Read what an LLM replied: the JSON object of a reply, and the changes that it asks for."""

import re
from collections.abc import Mapping

import msgspec
import numpy as np
import numpy.typing as npt

from benchmark.comparison.tables import Table

# a reader that knows the tool can favor it, so its prompt may hold none of these names
TOOL_NAMES = ("ebaml", "talktoebm", "t2ebm")


class UnblindedReaderError(ValueError):
    """The prompt of a reader names the tool that wrote the text."""


type Row = npt.NDArray[np.object_]
type JSON = float | str | list[JSON] | dict[str, JSON] | None


def read_json(text: str) -> dict[str, JSON]:
    """Read the JSON object of a reply.

    Parameters
    ----------
    text: str
        The reply, with or without words around the object.

    Returns
    -------
    dict[str, JSON]
        The widest object that ends at the last brace, or an empty mapping if the reply holds none.

    """
    end = text.rfind("}") + 1
    for found in re.finditer(r"\{", text):
        try:
            value: dict[str, JSON] = msgspec.json.decode(text[found.start() : end])
        except msgspec.DecodeError:
            continue
        return value
    return {}


def blind(prompt: str) -> str:
    """Check that a reader cannot see which tool wrote a text.

    Parameters
    ----------
    prompt: str
        The prompt of the reader.

    Returns
    -------
    str
        The same prompt.

    Raises
    ------
    UnblindedReaderError
        If the prompt names a compared tool.

    """
    named = [name for name in TOOL_NAMES if name in prompt.lower()]
    if named:
        msg = f"the prompt of the reader names {', '.join(named)}"
        raise UnblindedReaderError(msg)
    return prompt


def plain_name(name: str) -> str:
    """Write the name of a feature in the form that two spellings of it share.

    Parameters
    ----------
    name: str
        The name.

    Returns
    -------
    str
        The name in lower case, with one space for each gap.

    """
    # a text for a person writes "checking account" for the feature checking_account
    return re.sub(r"[\s_]+", " ", name).strip().lower()


def apply_changes(training: Table, person: Row, changes: Mapping[str, JSON]) -> Row | None:
    """Make the changes of a reply.

    Parameters
    ----------
    training: Table
        The training rows, which know the categories.
    person: Row
        The person.
    changes: Mapping[str, JSON]
        The new value of each changed feature.

    Returns
    -------
    Row | None
        The changed row, or ``None`` if a change names no feature, no number or no known category.

    """
    row = person.copy()
    positions = {plain_name(name): position for position, name in enumerate(training.names)}
    for written, value in changes.items():
        position = positions.get(plain_name(written))
        if position is None:
            return None
        name = training.names[position]
        if name in training.nominal:
            if str(value) not in set(training.rows[:, position].astype(str)):
                return None
            row[position] = str(value)
            continue
        try:
            row[position] = float(str(value))
        except ValueError:
            return None
    return row
