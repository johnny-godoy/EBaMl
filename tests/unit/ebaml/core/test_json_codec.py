"""Tests of the JSON text that ebaml writes and reads."""

from typing import TypedDict

import numpy as np
import pytest

from ebaml.core.json_codec import JSONDecodeError, from_json, from_json_as, to_json


class _Record(TypedDict):
    name: str
    count: int


def test_json_text_is_compact_by_default() -> None:
    assert to_json({"weights": [0.5, 2], "name": None}) == b'{"weights":[0.5,2],"name":null}'


def test_indented_json_text_puts_each_item_on_a_line_with_two_spaces_for_each_level() -> None:
    assert (
        to_json({"weights": [0.5], "empty": {}}, indent=True) == b'{\n  "weights": [\n    0.5\n  ],\n  "empty": {}\n}'
    )


def test_json_text_holds_numpy_arrays_and_numpy_numbers_as_json_values() -> None:
    assert to_json({"scores": np.array([1.5, -2.0]), "count": np.int64(3)}) == b'{"scores":[1.5,-2.0],"count":3}'


def test_a_value_that_json_cannot_hold_raises_a_type_error_that_names_its_type() -> None:
    with pytest.raises(TypeError, match="JSON cannot hold a value of type range"):
        to_json([range(2)])


def test_reading_json_text_gives_the_value_that_was_written() -> None:
    value = {"weights": [0.5, 2], "nested": {"flag": True, "name": "é"}}

    assert from_json(to_json(value, indent=True)) == value


def test_reading_json_from_a_string_gives_the_same_value_as_from_bytes() -> None:
    assert from_json('{"a": [1]}') == from_json(b'{"a": [1]}') == {"a": [1]}


def test_text_that_is_not_json_raises_a_decode_error_that_is_a_value_error() -> None:
    with pytest.raises(JSONDecodeError) as raised:
        from_json(b"{")

    assert isinstance(raised.value, ValueError)


def test_reading_json_into_a_typed_dict_gives_the_record() -> None:
    assert from_json_as(b'{"name": "age", "count": 3}', _Record) == {"name": "age", "count": 3}


def test_reading_json_into_a_generic_type_gives_the_value() -> None:
    assert from_json_as(b'{"low": 1, "high": 2.5}', dict[str, float]) == {"low": 1.0, "high": 2.5}


@pytest.mark.parametrize("text", [b'{"name": "age"}', b'{"name": "age", "count": "3"}', b"[]", b"{"])
def test_json_that_does_not_fit_the_type_raises_a_decode_error(text: bytes) -> None:
    with pytest.raises(JSONDecodeError):
        from_json_as(text, _Record)
