"""Tests of the reader of LLM replies."""

import numpy as np
import pytest
from benchmark.comparison.replies import Row, UnblindedReaderError, apply_changes, blind, read_json
from benchmark.comparison.tables import Table

PERSON: Row = np.array([10.0, 40.0, "clerk"], dtype=object)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"decision": 0}', {"decision": 0}),
        ('Here it is:\n```json\n{"changes": {"income": 5}}\n```', {"changes": {"income": 5}}),
        ("no object", {}),
        ("{broken", {}),
    ],
)
def test_the_json_object_of_a_reply_is_found(text: str, expected: dict[str, object]) -> None:
    assert read_json(text) == expected


def test_the_changes_of_a_reply_keep_the_types_of_the_columns(table: Table) -> None:
    changed = apply_changes(table, PERSON, {"income": "70", " Job": "pilot"})
    assert changed is not None
    assert changed.tolist() == [70.0, 40.0, "pilot"]
    assert PERSON.tolist() == [10.0, 40.0, "clerk"]


@pytest.mark.parametrize("changes", [{"salary": 70}, {"job": "judge"}, {"income": "a lot"}])
def test_a_change_that_the_table_does_not_know_is_unreadable(table: Table, changes: dict[str, float | str]) -> None:
    assert apply_changes(table, PERSON, changes) is None


def test_a_reader_never_sees_which_tool_wrote_the_text() -> None:
    assert blind("The text describes a graph.") == "The text describes a graph."
    with pytest.raises(UnblindedReaderError, match="ebaml"):
        blind("This text is from EBaMl.")
