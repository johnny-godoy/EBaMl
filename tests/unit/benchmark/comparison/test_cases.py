"""Tests of the split between the cases that a prompt is tuned on and the cases that test it."""

from pathlib import Path

import numpy as np
import pytest
from benchmark.comparison.cases import Part, TooFewCasesError, add_seen, case_key, choose, part_of, read_seen
from benchmark.comparison.replies import Row


def _rows(count: int) -> list[Row]:
    return [np.array([number, "nurse"], dtype=object) for number in range(count)]


def test_no_case_is_in_both_parts() -> None:
    rows = _rows(100)
    parts = [choose("d", rows, 40, part=part, seen=()) for part in Part]
    keys = [{case_key("d", row) for row in part} for part in parts]
    assert [len(found) for found in keys] == [40, 40]
    assert not keys[0] & keys[1]


def test_a_seen_case_is_never_held_out_again(tmp_path: Path) -> None:
    rows = _rows(50)
    used = choose("d", rows, 5, part=Part.HELD_OUT, seen=read_seen(tmp_path))
    add_seen(tmp_path, [case_key("d", row) for row in used])
    seen = read_seen(tmp_path)
    again = choose("d", rows, 5, part=Part.HELD_OUT, seen=seen)
    assert not {case_key("d", row) for row in again} & seen
    assert {part_of(key, seen) for key in seen} == {Part.DEVELOPMENT}


def test_the_list_of_seen_cases_only_grows(tmp_path: Path) -> None:
    add_seen(tmp_path, ["b"])
    add_seen(tmp_path, ["a"])
    assert read_seen(tmp_path) == {"a", "b"}


def test_a_copy_of_a_row_is_the_same_case() -> None:
    rows = _rows(30)
    once = choose("d", rows, 10, part=Part.HELD_OUT, seen=())
    twice = choose("d", [*rows, *rows], 10, part=Part.HELD_OUT, seen=())
    assert [case_key("d", row) for row in once] == [case_key("d", row) for row in twice]
    assert case_key("d", rows[0]) != case_key("another", rows[0])


def test_a_dataset_with_too_few_cases_does_not_shrink_the_sample() -> None:
    with pytest.raises(TooFewCasesError, match="the plan asks for 50"):
        choose("d", _rows(50), 50, part=Part.HELD_OUT, seen=())
