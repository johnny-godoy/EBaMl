"""Conditions that select rows of data: a column, an operator and a value.

A condition is data, not code: a caller such as an MCP tool passes the three parts, and no text is run. A row with a
missing value in the column meets no condition on that column, because nobody knows whether its value fits.
"""

import enum
import functools
import operator
import types
from collections.abc import Callable, Mapping, Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.custom_types import Frame, coerce_enum
from ebaml.core.exceptions import InvalidInstanceError


class RowOperator(enum.StrEnum):
    """How a condition compares the value of a row with its own value.

    A column of numbers accepts every operator. A column of texts or of ``true`` and ``false`` accepts ``EQUALS`` and
    ``NOT_EQUALS``.
    """

    EQUALS = "equals"
    NOT_EQUALS = "not_equals"
    LESS_THAN = "less_than"
    AT_MOST = "at_most"
    GREATER_THAN = "greater_than"
    AT_LEAST = "at_least"


# the comparison of each operator with an array of numbers or of texts
_COMPARISONS: Mapping[RowOperator, Callable[..., npt.NDArray[np.bool_]]] = types.MappingProxyType({
    RowOperator.EQUALS: operator.eq,
    RowOperator.NOT_EQUALS: operator.ne,
    RowOperator.LESS_THAN: operator.lt,
    RowOperator.AT_MOST: operator.le,
    RowOperator.GREATER_THAN: operator.gt,
    RowOperator.AT_LEAST: operator.ge,
})
_TEXT_OPERATORS = frozenset({RowOperator.EQUALS, RowOperator.NOT_EQUALS})


@attrs.frozen
class RowCondition:
    """One condition on a row: the value of ``feature`` compared with ``value``.

    Attributes
    ----------
    feature: str
        The column: a feature of the model, or another column of the data.
    comparison: RowOperator
        The operator, as a member or its text.
    value: str | float
        The value to compare with. A column of numbers needs a number, so ``0`` finds the rows with ``0.0``.

    Examples
    --------
    >>> RowCondition("age", "at_least", 40).comparison is RowOperator.AT_LEAST
    True

    """

    feature: str
    comparison: RowOperator = attrs.field(converter=functools.partial(coerce_enum, RowOperator))
    value: str | float

    def matches(self, data: Frame) -> npt.NDArray[np.bool_]:
        """Find the rows that meet the condition.

        Parameters
        ----------
        data: Frame
            The rows.

        Returns
        -------
        npt.NDArray[np.bool_]
            One flag for each row.

        Raises
        ------
        InvalidInstanceError
            If the data has no such column, the value is not a number for a column of numbers, or the operator needs
            numbers and the column has none.

        """
        if self.feature not in data.columns:
            msg = f"The data has no column {self.feature!r}. The columns are {list(data.columns)}."
            raise InvalidInstanceError(msg)
        column = data.get_column(self.feature)
        compare = _COMPARISONS[self.comparison]
        if column.dtype.is_numeric():
            numbers = column.to_numpy().astype(float)
            return compare(numbers, self._number()) & ~np.isnan(numbers)
        if self.comparison not in _TEXT_OPERATORS:
            allowed = " or ".join(sorted(_TEXT_OPERATORS))
            msg = f"The column {self.feature!r} holds no numbers, so {self.comparison} does not fit. Use {allowed}."
            raise InvalidInstanceError(msg)
        known: npt.NDArray[np.bool_] = ~column.is_null().to_numpy()
        return compare(np.array([str(item) for item in column.to_list()], dtype=object), str(self.value)) & known

    def _number(self) -> float:
        try:
            return float(self.value)
        except ValueError as error:
            msg = f"The column {self.feature!r} holds numbers, so the condition needs a number, not {self.value!r}."
            raise InvalidInstanceError(msg) from error


def matching_rows(data: Frame, conditions: Sequence[RowCondition]) -> npt.NDArray[np.bool_]:
    """Find the rows that meet every condition.

    Parameters
    ----------
    data: Frame
        The rows.
    conditions: Sequence[RowCondition]
        The conditions. Every row meets an empty list.

    Returns
    -------
    npt.NDArray[np.bool_]
        One flag for each row.

    """
    everyone = np.ones(len(data), dtype=bool)
    return functools.reduce(np.logical_and, [condition.matches(data) for condition in conditions], everyone)
