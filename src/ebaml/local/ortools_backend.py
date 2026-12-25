"""The OR-Tools backend of the covering solvers: MathOpt with HiGHS, SCIP or CP-SAT, and GLOP for the LP.

``OrToolsBackend`` implements ``MipBackend`` of ``ebaml.local.covering_backend``. It writes a ``CoveringModel`` as a
MathOpt model, sets the parameters of the chosen solver, and reads the answer back as a ``ModelResult``. This module is
the only module of ``ebaml`` that imports ``ortools``. Reach HiGHS only through MathOpt: a process that also imports
``highspy`` fails, because both packages ship their own HiGHS library.
"""

import datetime as dt
import enum
import math
from collections.abc import Callable, Mapping

import attrs
from ortools.math_opt import model_pb2
from ortools.math_opt.python import mathopt
from ortools.sat import sat_parameters_pb2

from ebaml.core import model_kernels
from ebaml.local.binary_program import BinaryProgram, ProgramResult
from ebaml.local.covering_backend import CoveringModel, ModelResult, ModelStatus, SolveSettings, Stop

# The feasibility tolerance of the solvers, far below the ε of the models, so that a solution almost always passes the
# check in Python.
_FEASIBILITY_TOLERANCE = 1e-9
# The step ``strengthenInequalities`` of the presolve of HiGHS can loop with no end, and it ignores the time limit.
# HiGHS runs it in the presolve, after a restart, and in the heuristics that solve a smaller integer model. All are off.
_HIGHS_LOOP_SWITCHES = (
    "mip_allow_restart",
    "mip_heuristic_run_rens",
    "mip_heuristic_run_rins",
    "mip_heuristic_run_root_reduced_cost",
)
# The bound of a solver is a float, so a cost may pass it by this.
_BOUND_TOLERANCE = 1e-9
# A variable of a solution is picked when its value is above this: a binary value is 0 or 1 up to the tolerance.
_PICKED = 0.5


class OrToolsSolver(enum.Enum):
    """The solver of OR-Tools that runs the integer models. The ``ortools`` wheel ships all three."""

    HIGHS = "highs"
    SCIP = "scip"
    CP_SAT = "cp_sat"


def _common_parameters(settings: SolveSettings, threads: int | None, *, heuristics: bool) -> mathopt.SolveParameters:
    first = settings.stop is Stop.FIRST
    # a solver divides the gap by the cost of its answer, and ``extra_cost`` is a share of the least cost
    gap = None if first else settings.extra_cost / (1 + settings.extra_cost)
    return mathopt.SolveParameters(
        time_limit=None if settings.time_limit is None else dt.timedelta(seconds=settings.time_limit),
        threads=threads,
        random_seed=settings.seed,
        relative_gap_tolerance=gap,
        absolute_gap_tolerance=None if first else 0.0,
        solution_limit=1 if first else None,
        heuristics=mathopt.Emphasis.HIGH if first and heuristics else None,
    )


def _highs_parameters(settings: SolveSettings) -> mathopt.SolveParameters:
    # HiGHS sets its threads only through its global options, so MathOpt rejects `threads` for it
    parameters = _common_parameters(settings, threads=None, heuristics=True)
    parameters.highs.double_options["mip_feasibility_tolerance"] = _FEASIBILITY_TOLERANCE
    parameters.highs.double_options["primal_feasibility_tolerance"] = _FEASIBILITY_TOLERANCE
    parameters.presolve = mathopt.Emphasis.OFF
    for switch in _HIGHS_LOOP_SWITCHES:
        parameters.highs.bool_options[switch] = False
    return parameters


def _scip_parameters(settings: SolveSettings) -> mathopt.SolveParameters:
    parameters = _common_parameters(settings, threads=1, heuristics=True)
    parameters.gscip.real_params["numerics/feastol"] = _FEASIBILITY_TOLERANCE
    return parameters


def _cp_sat_parameters(settings: SolveSettings) -> mathopt.SolveParameters:
    # CP-SAT rejects the heuristics emphasis of MathOpt, and scales the real coefficients to integers to this precision
    parameters = _common_parameters(settings, threads=1, heuristics=False)
    parameters.cp_sat.MergeFrom(sat_parameters_pb2.SatParameters(mip_wanted_precision=_FEASIBILITY_TOLERANCE))
    return parameters


@attrs.frozen
class _SolverSettings:
    solver_type: mathopt.SolverType
    parameters: Callable[[SolveSettings], mathopt.SolveParameters]


# The settings of each solver. A new solver is a new row.
_SOLVERS: Mapping[OrToolsSolver, _SolverSettings] = {
    OrToolsSolver.HIGHS: _SolverSettings(mathopt.SolverType.HIGHS, _highs_parameters),
    OrToolsSolver.SCIP: _SolverSettings(mathopt.SolverType.GSCIP, _scip_parameters),
    OrToolsSolver.CP_SAT: _SolverSettings(mathopt.SolverType.CP_SAT, _cp_sat_parameters),
}

# The signature of `mathopt.solve`. A test passes a double that obeys its contract.
type MathOptSolve = Callable[..., mathopt.SolveResult]


@attrs.frozen
class _MathOptModel:
    """A MathOpt model and the variable of each choice, in the order of ``CoveringModel.choices``."""

    model: mathopt.Model
    variables: list[mathopt.Variable]


def _mathopt_model(model: CoveringModel) -> _MathOptModel:
    """Write the covering model as a MathOpt model.

    Returns
    -------
    _MathOptModel
        The model and its variables.

    """
    built = mathopt.Model(name="covering")
    variables = [built.add_variable(lb=0.0, ub=1.0, is_integer=model.integer) for _ in model.choices]
    for members in model.group_members:
        built.add_linear_constraint(mathopt.fast_sum(variables[member] for member in members) <= 1)
    for row, need in zip(model.margin_rows, model.margin_needs, strict=True):
        built.add_linear_constraint(
            mathopt.fast_sum(coefficient * variable for coefficient, variable in zip(row, variables, strict=True))
            >= need,
        )
    if model.max_picks is not None:
        built.add_linear_constraint(mathopt.fast_sum(variables) <= model.max_picks)
    costs = model.costs or [1.0] * len(variables)
    built.minimize(mathopt.fast_sum(cost * variable for cost, variable in zip(costs, variables, strict=True)))
    return _MathOptModel(built, variables)


# The status of each end of a solve that has a meaning of its own. Every other end counts as a solve with no proof.
_STATUS: Mapping[mathopt.TerminationReason, ModelStatus] = {
    mathopt.TerminationReason.OPTIMAL: ModelStatus.OPTIMAL,
    mathopt.TerminationReason.INFEASIBLE: ModelStatus.INFEASIBLE,
}


def _status_with_extra_cost(result: mathopt.SolveResult, extra_cost: float) -> ModelStatus:
    """Check the claim of a solver that ended inside the gap, with the bound that it proved.

    The solvers define the gap in different ways: CP-SAT divides it by at least 1, which is too weak for a small cost.

    Returns
    -------
    ModelStatus
        ``WITHIN_EXTRA_COST``, or ``FEASIBLE`` if the bound does not show it.

    """
    limit = (1 + extra_cost) * result.termination.objective_bounds.dual_bound + _BOUND_TOLERANCE
    return ModelStatus.WITHIN_EXTRA_COST if result.objective_value() <= limit else ModelStatus.FEASIBLE


def _program_model(program: BinaryProgram) -> mathopt.Model:
    """Write a binary program as a MathOpt model, from its protocol buffer.

    A linear expression for each row makes the build of a large program slower than its solve, so the function fills
    the sparse matrix of the protocol buffer at once.

    Parameters
    ----------
    program: BinaryProgram
        The program.

    Returns
    -------
    mathopt.Model
        The model, with one binary variable for each cost, in the order of the costs.

    """
    proto = model_pb2.ModelProto(name="program")
    variable_count = len(program.costs)
    proto.variables.ids.extend(range(variable_count))
    proto.variables.lower_bounds.extend([0.0] * variable_count)
    proto.variables.upper_bounds.extend([1.0] * variable_count)
    proto.variables.integers.extend([True] * variable_count)
    costed = [(index, cost) for index, cost in enumerate(program.costs) if cost]
    proto.objective.linear_coefficients.ids.extend(index for index, _ in costed)
    proto.objective.linear_coefficients.values.extend(cost for _, cost in costed)
    constraint_count = len(program.constraints)
    proto.linear_constraints.ids.extend(range(constraint_count))
    for row, constraint in enumerate(program.constraints):
        proto.linear_constraints.lower_bounds.append(-math.inf if constraint.lower is None else constraint.lower)
        proto.linear_constraints.upper_bounds.append(math.inf if constraint.upper is None else constraint.upper)
        # the protocol buffer needs the columns of a row in increasing order
        entries = sorted(zip(constraint.indices, constraint.coefficients, strict=True))
        proto.linear_constraint_matrix.row_ids.extend([row] * len(entries))
        proto.linear_constraint_matrix.column_ids.extend(index for index, _ in entries)
        proto.linear_constraint_matrix.coefficients.extend(coefficient for _, coefficient in entries)
    return mathopt.Model.from_model_proto(proto)


@attrs.frozen
class OrToolsBackend:
    """Solve the covering models with OR-Tools MathOpt.

    The integer model runs on the chosen solver with one thread (HiGHS sets its own) and the seed of the call, so the
    same model gives the same answer. The LP relaxation runs on GLOP. ``Stop.OPTIMAL`` sets the gap tolerances to zero,
    or the relative one to the gap of ``SolveSettings.extra_cost``.
    ``Stop.FIRST`` stops at the first solution, with the heuristics of HiGHS and SCIP turned up.
    HiGHS runs with no presolve, because its presolve can loop past the time limit.

    Attributes
    ----------
    solver: OrToolsSolver
        The solver of the integer models. The default is HiGHS.
    solve_function: MathOptSolve
        The function that solves a MathOpt model. The default is ``mathopt.solve``. A test passes a double.

    Examples
    --------
    >>> from ebaml.local.covering_backend import CoveringModel, SolveSettings
    >>> model = CoveringModel([], [[]], [0.0], [], max_picks=None, integer=True)
    >>> OrToolsBackend().solve(model, SolveSettings(seed=0)).status
    <ModelStatus.OPTIMAL: 'optimal'>

    """

    solver: OrToolsSolver = OrToolsSolver.HIGHS
    solve_function: MathOptSolve = attrs.field(default=mathopt.solve, kw_only=True, repr=False)

    def solve(self, model: CoveringModel, settings: SolveSettings) -> ModelResult:
        """Solve the model, and read the answer back.

        Parameters
        ----------
        model: CoveringModel
            The model, integer or LP.
        settings: SolveSettings
            The seed, the time limit and the stopping rule.

        Returns
        -------
        ModelResult
            ``OPTIMAL`` or ``INFEASIBLE`` when the solver proves it, ``FEASIBLE`` for a solution with no proof, and
            ``NO_SOLUTION`` otherwise.

        """
        built = _mathopt_model(model)
        if model.integer:
            solver = _SOLVERS[self.solver]
            parameters = solver.parameters(settings)
            result = self.solve_function(built.model, solver.solver_type, params=parameters)
        else:
            result = self.solve_function(
                built.model,
                mathopt.SolverType.GLOP,
                params=mathopt.SolveParameters(threads=1),
            )
        status = _STATUS.get(result.termination.reason, ModelStatus.FEASIBLE)
        if status is ModelStatus.OPTIMAL and settings.extra_cost:
            status = _status_with_extra_cost(result, settings.extra_cost)
        if status is ModelStatus.INFEASIBLE:
            return ModelResult(status)
        if not result.has_primal_feasible_solution():
            return ModelResult(ModelStatus.NO_SOLUTION)
        values = result.variable_values()
        positions = model_kernels.picked([values[variable] for variable in built.variables], _PICKED)
        picks = [model.choices[position] for position in positions]
        return ModelResult(status, sorted(picks), result.objective_value())

    def solve_program(self, program: BinaryProgram, settings: SolveSettings) -> ProgramResult:
        """Solve a binary program on the chosen solver, and read the answer back.

        Parameters
        ----------
        program: BinaryProgram
            The program.
        settings: SolveSettings
            The seed, the time limit and the stopping rule.

        Returns
        -------
        ProgramResult
            ``OPTIMAL`` or ``INFEASIBLE`` when the solver proves it, ``FEASIBLE`` for a solution with no proof, and
            ``NO_SOLUTION`` otherwise. The bound is the best bound that the solver proved.

        """
        built = _program_model(program)
        solver = _SOLVERS[self.solver]
        result = self.solve_function(built, solver.solver_type, params=solver.parameters(settings))
        status = _STATUS.get(result.termination.reason, ModelStatus.FEASIBLE)
        if status is ModelStatus.INFEASIBLE:
            return ProgramResult(status)
        bound = result.termination.objective_bounds.dual_bound
        if not result.has_primal_feasible_solution():
            return ProgramResult(ModelStatus.NO_SOLUTION, bound=bound if math.isfinite(bound) else None)
        values = result.variable_values()
        # the variable ids are the positions of the costs (``_program_model``)
        picked = model_kernels.picked([value for _, value in sorted((v.id, x) for v, x in values.items())], _PICKED)
        return ProgramResult(status, picked, result.objective_value(), bound if math.isfinite(bound) else None)
