"""A program over binary variables, and the contract of the library that solves it.

The searches of a model with pair terms write their exact problems as programs of this kind: one variable for each
value of a feature, one for each cell of a pair term, and linear constraints that tie them together
(``ebaml.local.pair_programs``). ``BinaryProgram`` holds plain numbers, with no type of a library. A
``ProgramBackend`` solves it. ``ebaml.local.ortools_backend`` holds the backend of OR-Tools.
"""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import attrs

from ebaml.local.covering_backend import ModelStatus, SolveSettings


@attrs.frozen
class LinearConstraint:
    """A linear constraint ``lower <= sum(coefficients[k] * x[indices[k]]) <= upper``.

    Attributes
    ----------
    indices: Sequence[int]
        The variables of the sum.
    coefficients: Sequence[float]
        The coefficient of each variable, in the order of ``indices``.
    lower: float | None
        The lower limit of the sum, or ``None`` for no limit.
    upper: float | None
        The upper limit of the sum, or ``None`` for no limit.

    """

    indices: Sequence[int]
    coefficients: Sequence[float]
    lower: float | None = None
    upper: float | None = None


@attrs.frozen
class BinaryProgram:
    """Minimize the cost of the variables that are 1, under linear constraints.

    Attributes
    ----------
    costs: Sequence[float]
        The cost of each variable. The number of variables is its length.
    constraints: Sequence[LinearConstraint]
        The constraints.

    """

    costs: Sequence[float]
    constraints: Sequence[LinearConstraint]


@attrs.frozen
class ProgramResult:
    """The answer of a backend to a binary program.

    Attributes
    ----------
    status: ModelStatus
        How the solve ended.
    picked: list[int]
        The variables that are 1 in the solution, in increasing order. Empty without a solution.
    objective: float | None
        The cost of the solution, or ``None`` without a solution.
    bound: float | None
        A cost that no solution beats, as the solver proved it, or ``None`` if the solver gave none.

    """

    status: ModelStatus
    picked: list[int] = attrs.field(factory=list)
    objective: float | None = None
    bound: float | None = None


@runtime_checkable
class ProgramBackend(Protocol):
    """A library that solves binary programs."""

    def solve_program(self, program: BinaryProgram, settings: SolveSettings) -> ProgramResult:
        """Solve the program.

        Parameters
        ----------
        program: BinaryProgram
            The program.
        settings: SolveSettings
            The seed and the time limit.

        Returns
        -------
        ProgramResult
            The status, the solution and the bound.

        """
        ...
