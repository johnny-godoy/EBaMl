"""The settings of the searches of a model with pair terms: the solver library, the time limit and the seed.

A model with pair terms has no sorting algorithm and no greedy algorithm that is exact, so each search is a binary
program (``ebaml.local.pair_programs``). The user chooses the solver library and the time limit with
``LocalOptions.search``, as for a covering problem, and only ``MipCover`` offers them.
"""

import attrs

from ebaml.core.exceptions import OptionRangeError
from ebaml.local.binary_program import BinaryProgram, ProgramBackend, ProgramResult
from ebaml.local.covering_backend import SolveSettings, Stop
from ebaml.local.covering_problem import MARGIN_EPSILON
from ebaml.local.covering_solvers import CoveringSolver, MipCover


@attrs.frozen
class PairSearch:
    """How to solve the binary programs of one fact.

    Attributes
    ----------
    backend: ProgramBackend
        The library that solves a program.
    time_limit: float
        The most seconds that one solve runs.
    seed: int
        The seed of the solver.

    """

    backend: ProgramBackend
    time_limit: float
    seed: int

    def solve(self, program: BinaryProgram) -> ProgramResult:
        """Solve a program to its optimum, or until the time limit.

        Parameters
        ----------
        program: BinaryProgram
            The program.

        Returns
        -------
        ProgramResult
            The answer of the solver.

        """
        return self.backend.solve_program(program, SolveSettings(self.seed, self.time_limit, Stop.OPTIMAL))


def pair_search(search: CoveringSolver, seed: int) -> PairSearch:
    """Read the settings of the searches from the ``search`` option.

    Parameters
    ----------
    search: CoveringSolver
        ``LocalOptions.search``.
    seed: int
        ``LocalOptions.seed``.

    Returns
    -------
    PairSearch
        The settings.

    Raises
    ------
    OptionRangeError
        If the search is not a ``MipCover``, or its backend cannot solve a binary program.

    """
    # one check at the edge: the other solvers have no integer program, so they cannot answer for a pairwise model
    if not isinstance(search, MipCover) or not isinstance(search.backend, ProgramBackend):
        msg = (
            "A model with pair terms needs search=MipCover(...) with a backend that solves binary programs, such as"
            f" OrToolsBackend. Got {search!r}."
        )
        raise OptionRangeError(msg)
    return PairSearch(search.backend, search.time_limit, seed)


def margin_epsilon(scale: float) -> float:
    """Return the least size of a margin that a program asks for, so that the solver can see ``>`` and ``<``.

    Parameters
    ----------
    scale: float
        The size of the numbers of the margin.

    Returns
    -------
    float
        The share ``MARGIN_EPSILON`` of the scale. The check in Python then tests the strict inequality.

    """
    return MARGIN_EPSILON * scale
