"""Write and read JSON text with msgspec.

Every module of ``ebaml`` writes and reads JSON through this module, so that one place holds the options: two spaces
of indentation for text that a person reads, and the conversion of numpy values. A numpy array becomes a JSON array,
and a numpy number becomes a JSON number. `from_json_as` reads a document into a type, and rejects text that does not
fit the type.
"""

from types import GenericAlias

import msgspec
import numpy as np

from ebaml.core.custom_types import JSONValue

JSONDecodeError = msgspec.DecodeError
"""The error that `from_json` and `from_json_as` raise for text that is not valid JSON, or that does not fit the type.

It is a subclass of `ValueError`.
"""


# nosemgrep: ebaml-no-object-type -- msgspec gives the hook every value that it cannot write, of any type
def _builtin_value(value: object) -> JSONValue:
    """Convert a numpy value that msgspec cannot write into Python values.

    Returns
    -------
    JSONValue
        The value as Python numbers and lists.

    Raises
    ------
    TypeError
        If the value is not a numpy array or a numpy number.

    """
    if isinstance(value, np.ndarray | np.generic):
        builtin: JSONValue = value.tolist()
        return builtin
    msg = f"JSON cannot hold a value of type {type(value).__name__}"
    raise TypeError(msg)


# nosemgrep: ebaml-no-object-type -- msgspec writes JSON values, TypedDicts and attrs classes; no union names them
def to_json(value: object, *, indent: bool = False) -> bytes:
    """Write a value as JSON text.

    Parameters
    ----------
    value
        The value: a JSON value, a `TypedDict` record or an attrs instance. It can hold numpy arrays and numpy numbers.
    indent
        If true, put each item on its own line, with two spaces of indentation for each level.

    Returns
    -------
    bytes
        The JSON text, in UTF-8. A value that JSON cannot hold raises `TypeError`.

    Examples
    --------
    >>> to_json({"weights": [0.5, 2]})
    b'{"weights":[0.5,2]}'

    """
    text = msgspec.json.encode(value, enc_hook=_builtin_value)
    return msgspec.json.format(text, indent=2) if indent else text


def from_json(text: bytes | str) -> JSONValue:
    """Read a value from JSON text.

    Parameters
    ----------
    text
        The JSON text.

    Returns
    -------
    JSONValue
        The value.

    Examples
    --------
    >>> from_json(b'{"weights": [0.5, 2]}')
    {'weights': [0.5, 2]}

    """
    # msgspec cannot analyze the recursive alias JSONValue, so it decodes into the untyped Python values of JSON
    value: JSONValue = msgspec.json.decode(text)
    return value


def from_json_as[RecordT](text: bytes | str, record_type: type[RecordT] | GenericAlias) -> RecordT:
    """Read a JSON document into a type, and check that the document fits the type.

    Parameters
    ----------
    text
        The JSON text.
    record_type
        The type of the document: a `TypedDict`, an attrs class, or a generic type such as ``dict[str, float]``.

    Returns
    -------
    RecordT
        The document.

    Examples
    --------
    >>> from_json_as(b'{"age": 0.5}', dict[str, float])
    {'age': 0.5}

    """
    # the stubs of msgspec type the result of a GenericAlias as Any, and record_type names the type of the document
    document: RecordT = msgspec.json.decode(text, type=record_type)
    return document
