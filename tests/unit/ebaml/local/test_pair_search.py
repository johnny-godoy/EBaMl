"""Tests of the settings of the searches of a model with pair terms."""

import pytest

from ebaml.core.exceptions import OptionRangeError
from ebaml.local.binary_program import BinaryProgram, ProgramResult
from ebaml.local.covering_backend import ModelStatus, Stop
from ebaml.local.covering_problem import MARGIN_EPSILON
from ebaml.local.covering_solvers import GreedyCover, MipCover
from ebaml.local.ortools_backend import OrToolsBackend
from ebaml.local.pair_search import PairSearch, margin_epsilon, pair_search
from tests.unit.ebaml.local.conftest import ScriptedBackend, ScriptedPrograms


def test_the_search_of_a_user_gives_its_backend_time_limit_and_seed() -> None:
    backend = OrToolsBackend()
    assert pair_search(MipCover(backend, time_limit=3.0), 5) == PairSearch(backend, 3.0, 5)


@pytest.mark.parametrize("search", [GreedyCover(), MipCover(ScriptedBackend())])
def test_a_search_without_a_program_solver_is_rejected_with_the_fix(search: GreedyCover | MipCover) -> None:
    with pytest.raises(OptionRangeError, match=r"search=MipCover\(\.\.\.\)"):
        pair_search(search, 0)


def test_a_solve_asks_the_backend_for_the_optimum_with_the_seed_and_the_time_limit() -> None:
    backend = ScriptedPrograms(lambda _call, _program: ProgramResult(ModelStatus.INFEASIBLE))
    answer = PairSearch(backend, 2.5, 9).solve(BinaryProgram([1.0], []))
    ((_, settings),) = backend.calls
    assert (answer.status, settings.seed, settings.time_limit, settings.stop) == (
        ModelStatus.INFEASIBLE,
        9,
        2.5,
        Stop.OPTIMAL,
    )


def test_the_margin_epsilon_is_the_share_of_the_scale() -> None:
    assert margin_epsilon(8.0) == pytest.approx(8.0 * MARGIN_EPSILON)
