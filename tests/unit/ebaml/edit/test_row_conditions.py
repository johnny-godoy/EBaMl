"""Tests of the conditions that select rows of data."""

import numpy as np
import pytest

from ebaml.core.exceptions import InvalidInstanceError, InvalidOptionError
from ebaml.edit.row_conditions import RowCondition, RowOperator, matching_rows
from tests.unit.ebaml.conftest import PandasFrame, as_frame, frame_of_columns


@pytest.fixture
def people() -> PandasFrame:
    return frame_of_columns({
        "age": np.array([20.0, 40.0, np.nan, 60.0]),
        "city": np.array(["Rome", None, "Oslo", "Rome"], dtype=object),
        "member": np.array([True, False, True, False]),
    })


@pytest.mark.parametrize(
    ("comparison", "expected"),
    [
        (RowOperator.EQUALS, [False, True, False, False]),
        # the row with no age meets no condition on the age
        (RowOperator.NOT_EQUALS, [True, False, False, True]),
        (RowOperator.LESS_THAN, [True, False, False, False]),
        (RowOperator.AT_MOST, [True, True, False, False]),
        (RowOperator.GREATER_THAN, [False, False, False, True]),
        (RowOperator.AT_LEAST, [False, True, False, True]),
    ],
)
def test_each_operator_compares_numbers(people: PandasFrame, comparison: RowOperator, expected: list[bool]) -> None:
    for value in (40, 40.0, "40"):
        assert RowCondition("age", comparison, value).matches(as_frame(people)).tolist() == expected
    assert RowCondition("age", comparison.value, 40).comparison is comparison


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        (RowCondition("city", "equals", "Rome"), [True, False, False, True]),
        (RowCondition("city", "not_equals", "Rome"), [False, False, True, False]),
        (RowCondition("city", "not_equals", "None"), [True, False, True, True]),
        (RowCondition("member", "equals", True), [True, False, True, False]),  # ruff: ignore[boolean-positional-value-in-call] -- the value of the condition is a boolean
        (RowCondition("member", "not_equals", "True"), [False, True, False, True]),
    ],
)
def test_a_column_of_texts_or_booleans_compares_texts(
    people: PandasFrame,
    condition: RowCondition,
    expected: list[bool],
) -> None:
    assert condition.matches(as_frame(people)).tolist() == expected


def test_a_condition_names_what_does_not_fit(people: PandasFrame) -> None:
    data = as_frame(people)
    with pytest.raises(InvalidInstanceError, match=r"no column 'sex'. The columns are \['age', 'city', 'member'\]"):
        RowCondition("sex", "equals", "f").matches(data)
    with pytest.raises(InvalidInstanceError, match="'age' holds numbers, so the condition needs a number, not 'old'"):
        RowCondition("age", "equals", "old").matches(data)
    with pytest.raises(
        InvalidInstanceError,
        match=r"'city' holds no numbers, so at_least does not fit\. Use equals or not_eq",
    ):
        RowCondition("city", "at_least", 3).matches(data)
    with pytest.raises(InvalidOptionError, match="AT_LEAST"):
        RowCondition("age", "is", 3)


def test_the_rows_meet_every_condition(people: PandasFrame) -> None:
    data = as_frame(people)
    both = [RowCondition("city", "equals", "Rome"), RowCondition("age", "greater_than", 30)]
    assert matching_rows(data, both).tolist() == [False, False, False, True]
    assert matching_rows(data, []).tolist() == [True] * 4
