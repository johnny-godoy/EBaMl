"""The counterfactual of a prediction of a model with pair terms: the fewest changes, or the cheapest plan.

A pair term makes the effect of a change depend on the other features, so sorting does not solve the problem. The search
is a binary program (``ebaml.local.pair_programs``): each feature takes one atom, a feature that takes another atom than
the instance is *changed*, and the program minimizes the cost of the changes under the condition on the margin. The
condition follows the claim of the counterfactual, and each term that a change brings in moves by ``deviation_weight``
deviations against the claim, as in the additive case. A term that keeps the bin or the cell of the instance keeps its
fitted score. A claim with one margin leaves out the atoms that no cheapest plan needs (``ebaml.local.pair_reduction``).

The solver proves a plan the smallest, or the cheapest, only when it ends with the optimum before its time limit. No
Lean theorem covers the program yet, so each result says so (``docs/pair-programs-proof.md``).
"""

from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.exceptions import SearchLimitError
from ebaml.local.binary_program import LinearConstraint
from ebaml.local.costs import check_costs
from ebaml.local.counterfactuals import Totals, collect_plans, exclude_used_bins
from ebaml.local.covering_backend import ModelStatus
from ebaml.local.decisions import Margin
from ebaml.local.fact_types import Change, Counterfactual, LocalOptions
from ebaml.local.local_kinds import LocalKind, PredictionFrame
from ebaml.local.minimality import MinimalityStatus
from ebaml.local.pair_elimination import PairSum
from ebaml.local.pair_model import PairwiseModel, Shifts
from ebaml.local.pair_programs import Layout, atom_coefficients, margin_sum, undominated_atoms
from ebaml.local.pair_reduction import PlanProblem, atoms_of_cheapest_plans
from ebaml.local.pair_search import margin_epsilon, pair_search

# A cost that a solver proves optimal is exact up to this relative error of its arithmetic.
_COST_TOLERANCE = 1e-9


@attrs.frozen
class _Claim:
    """What a plan must reach: every margin of ``margins`` holds (a target class), or the one margin fails (a flip)."""

    margins: tuple[Margin, ...]
    holds: bool

    def shift(self, totals: Totals) -> float:
        """Give the number of deviations that the score of a changed term moves by, against the claim.

        Returns
        -------
        float
            Negative for a claim that holds, because the score moves down, and positive for a claim that fails.

        """
        return -totals.deviation_weight if self.holds else totals.deviation_weight

    @property
    def low_is_better(self) -> float:
        """The factor that makes a lower margin the better one: a flip wants it low, and a claim that holds high."""
        return -1.0 if self.holds else 1.0


@attrs.frozen
class _Solved:
    """The best assignment of the program of one claim, with what the solver proved about its cost."""

    claim: _Claim
    assignment: list[int]
    cost: float
    bound: float
    optimal: bool


@attrs.frozen
class _Program:
    """The layout of a program, the constraints of its question and the cost of each variable that has one."""

    layout: Layout
    constraints: list[LinearConstraint]
    costs: dict[int, float]


def _atom_costs(
    model: PairwiseModel,
    feature_index: int,
    atoms: npt.NDArray[np.intp],
    bin_costs: Sequence[float],
) -> npt.NDArray[np.float64]:
    """Read the cost of each atom of a feature: that of its bin, and nothing for the atom of the instance.

    Returns
    -------
    npt.NDArray[np.float64]
        The costs, in the order of ``atoms``.

    """
    feature_atoms = model.atoms[feature_index]
    return np.where(atoms == feature_atoms.instance, 0.0, np.array(bin_costs)[feature_atoms.main_bins[atoms]])


def _reduced(
    model: PairwiseModel,
    domains: Sequence[npt.NDArray[np.intp]],
    shortfall: PairSum,
    costs: Sequence[Sequence[float]],
    options: LocalOptions,
) -> list[npt.NDArray[np.intp]]:
    """Remove the atoms that no cheapest plan needs (``ebaml.local.pair_reduction``).

    Parameters
    ----------
    model: PairwiseModel
        The model.
    domains: Sequence[npt.NDArray[np.intp]]
        For each feature, the atoms that it may take.
    shortfall: PairSum
        How much an assignment misses the claim by. The claim holds at zero or less.
    costs: Sequence[Sequence[float]]
        The cost of each bin of each feature.
    options: LocalOptions
        Uses ``recourse.max_changes``.

    Returns
    -------
    list[npt.NDArray[np.intp]]
        For each feature, the atoms that stay.

    """
    problem = PlanProblem(
        costs=[_atom_costs(model, index, atoms, costs[index]) for index, atoms in enumerate(domains)],
        changes=[atoms != instance for atoms, instance in zip(domains, model.instance, strict=True)],
        shortfall=shortfall,
        max_changes=options.recourse.max_changes,
    )
    return [atoms[kept] for atoms, kept in zip(domains, atoms_of_cheapest_plans(problem), strict=True)]


def _program_for(
    model: PairwiseModel,
    claim: _Claim,
    totals: Totals,
    options: LocalOptions,
    costs: Sequence[Sequence[float]],
) -> _Program:
    """Write the structure, the condition on the margins and the costs of one program.

    Parameters
    ----------
    model: PairwiseModel
        The model, with the atoms that each feature may reach.
    claim: _Claim
        The margins and whether they hold or fail.
    totals: Totals
        The intercepts and the number of deviations to move a score by.
    options: LocalOptions
        Uses ``recourse.max_changes``.
    costs: Sequence[Sequence[float]]
        The cost of each bin of each feature.

    Returns
    -------
    _Program
        The layout, the constraints of the question and the cost of each variable that has one.

    """
    all_terms = [model.terms(margin.offset(totals.intercepts), margin.sign, margin.columns) for margin in claim.margins]
    shifts = Shifts(claim.shift(totals), 0.0)
    domains = []
    for index, _ in enumerate(model.atoms):
        reachable = np.flatnonzero(model.reachable(index)).astype(np.intp)
        coefficients = [atom_coefficients(model, terms, index, reachable, shifts) for terms in all_terms]
        vectors = np.stack(
            [
                _atom_costs(model, index, reachable, costs[index]),
                *(claim.low_is_better * coefficient for coefficient in coefficients),
            ],
            axis=1,
        )
        domains.append(undominated_atoms(model, index, reachable, vectors))
    margins = [margin_sum(model, terms, domains, shifts) for terms in all_terms]
    # the reduction keeps the size of the condition, so the smaller program has the plans of the full one
    gaps = [margin_epsilon(margin.scale) for margin in margins]
    if len(margins) == 1:
        domains = _reduced(model, domains, margins[0].scaled(claim.low_is_better, gaps[0]), costs, options)
    layout = Layout.build(model, domains)
    constraints = []
    for terms, gap in zip(all_terms, gaps, strict=True):
        expression = layout.expression(terms, shifts)
        if claim.holds:
            constraints.append(
                LinearConstraint(expression.indices, expression.coefficients, lower=gap - expression.constant),
            )
        else:
            constraints.append(
                LinearConstraint(expression.indices, expression.coefficients, upper=-gap - expression.constant),
            )
    changed = {
        variable: float(costs[index][int(atoms.main_bins[atom])])
        for index, (atoms, variables) in enumerate(zip(model.atoms, layout.atom_variables, strict=True))
        for atom, variable in variables.items()
        if atom != atoms.instance
    }
    if options.recourse.max_changes is not None:
        constraints.append(
            LinearConstraint(list(changed), [1.0] * len(changed), upper=float(options.recourse.max_changes)),
        )
    return _Program(layout, constraints, changed)


def _holds(model: PairwiseModel, claim: _Claim, totals: Totals, assignment: list[int]) -> bool:
    """Check the claim for an assignment with the strict inequality, as the paper defines it.

    Returns
    -------
    bool
        True if every margin of the claim holds, or the margin of the claim fails.

    """
    values = [
        model.margin(
            model.terms(margin.offset(totals.intercepts), margin.sign, margin.columns),
            assignment,
            Shifts(claim.shift(totals), 0.0),
        )
        for margin in claim.margins
    ]
    return all(value > 0 for value in values) if claim.holds else all(value < 0 for value in values)


def _solve(
    model: PairwiseModel,
    claim: _Claim,
    totals: Totals,
    options: LocalOptions,
    costs: Sequence[Sequence[float]],
) -> _Solved | None:
    """Solve the program of one claim.

    Returns
    -------
    _Solved | None
        The best assignment, or None if the solver proves that no assignment reaches the claim.

    Raises
    ------
    SearchLimitError
        If the time limit ends with no assignment and no proof that none exists.

    """
    search = pair_search(options.search, options.seed)
    program = _program_for(model, claim, totals, options, costs)
    result = search.solve(program.layout.program(program.costs, program.constraints))
    if result.status is ModelStatus.INFEASIBLE:
        return None
    if result.objective is None:
        msg = (
            f"The search for a counterfactual found no plan in {search.time_limit} s, and it did not prove that none"
            " exists. Raise the time limit: LocalOptions(search=MipCover(time_limit=...))."
        )
        raise SearchLimitError(msg)
    optimal = result.status is ModelStatus.OPTIMAL
    # the objective of the solver has rounding errors, such as 0.9999999999999999 for one change
    cost = sum(program.costs.get(variable, 0.0) for variable in result.picked)
    return _Solved(
        claim,
        program.layout.assignment(result.picked),
        cost,
        cost if optimal else (result.bound or 0.0),
        optimal,
    )


def _view_score(scores: Sequence[float], columns: tuple[int, int] | None) -> float:
    """Read the score that a margin compares: the only output, or the winner minus the rival.

    Returns
    -------
    float
        The score.

    """
    return scores[0] if columns is None else scores[columns[0]] - scores[columns[1]]


def _changes(model: PairwiseModel, assignment: list[int], columns: tuple[int, int] | None) -> list[Change]:
    """List the changes of an assignment: for each changed feature, the effect of that change alone.

    Parameters
    ----------
    model: PairwiseModel
        The model.
    assignment: list[int]
        The atom of each feature.
    columns: tuple[int, int] | None
        The two outputs whose scores the effect compares, or ``None`` for a model with one output.

    Returns
    -------
    list[Change]
        One change for each feature that takes another atom than the instance.

    """
    instance = model.instance
    base = _view_score(model.output_scores(instance).scores, columns)
    changes = []
    for index, (feature, atoms, atom) in enumerate(zip(model.features, model.atoms, assignment, strict=True)):
        if atom == instance[index]:
            continue
        alone = [*instance[:index], atom, *instance[index + 1 :]]
        effect = _view_score(model.output_scores(alone).scores, columns) - base
        changes.append(Change(feature.name, feature.label, atoms.labels[atom], effect, int(atoms.main_bins[atom])))
    return changes


def _best_plan(
    model: PairwiseModel,
    frame: PredictionFrame,
    totals: Totals,
    solved: Sequence[_Solved],
    columns: tuple[int, int] | None,
) -> Counterfactual:
    """Build the counterfactual of the cheapest solved program, and say what the solvers proved.

    The plan is the cheapest only if its own program ended with the optimum and no other program has a bound below
    its cost. The check in Python tests the strict inequality of the claim. A plan that fails it is a near tie.

    Returns
    -------
    Counterfactual
        The plan.

    """
    best = min(solved, key=lambda candidate: candidate.cost)
    others = [candidate for candidate in solved if candidate is not best]
    tolerance = _COST_TOLERANCE * max(1.0, abs(best.cost))
    proved = best.optimal and all(other.bound >= best.cost - tolerance for other in others)
    verified = _holds(model, best.claim, totals, best.assignment)
    if not verified:
        status = MinimalityStatus.FLOAT_NEAR_TIE
    else:
        status = MinimalityStatus.SOLVER_PROOF if proved else MinimalityStatus.UNPROVED
    outcome = frame.after(best.claim.margins[0], model.output_scores(best.assignment).scores)
    bound = min([best.bound, *(other.bound for other in others)])
    return Counterfactual(
        changes=_changes(model, best.assignment, columns),
        new_decision=outcome.decision,
        new_output=outcome.output,
        minimality=status,
        cost=best.cost,
        cost_lower_bound=best.cost if status is MinimalityStatus.SOLVER_PROOF else max(0.0, bound),
    )


def _one_plan(
    model: PairwiseModel,
    frame: PredictionFrame,
    totals: Totals,
    kind: LocalKind,
    options: LocalOptions,
) -> Counterfactual | None:
    """Find one plan: the target class if there is one, else the fewest changes that make one margin fail.

    Returns
    -------
    Counterfactual | None
        The plan, or None if no plan exists under the options.

    """
    costs = options.recourse.costs.costs(model.features)
    check_costs(model.features, costs)
    if options.target_class is not None:
        margins = kind.target_margins(options.target_class, frame)
        claims = [_Claim(margins, holds=True)]
        # the change of a target plan is read against the predicted class
        columns = (margins[0].columns[0], frame.column) if margins[0].columns else None
    else:
        claims = [_Claim((margin,), holds=False) for margin in frame.side.margins]
        columns = None
    solved = [found for claim in claims if (found := _solve(model, claim, totals, options, costs)) is not None]
    if not solved:
        return None
    return _best_plan(model, frame, totals, solved, columns)


def _exclude(model: PairwiseModel, plan: Counterfactual) -> PairwiseModel:
    """Remove from the reachable bins each pair of a feature and a bin that a plan uses.

    Returns
    -------
    PairwiseModel
        The model, whose reachable bins leave out the bins of the plan.

    """
    return attrs.evolve(model, features=exclude_used_bins(model.features, plan))


def choose_pair_counterfactuals(
    model: PairwiseModel,
    frame: PredictionFrame,
    totals: Totals,
    *,
    kind: LocalKind,
    options: LocalOptions,
) -> list[Counterfactual]:
    """Find the plans that the options ask for: the target class if there is one, else a flip.

    Plan ``k + 1`` avoids each bin that an earlier plan moved a feature to.

    Parameters
    ----------
    model: PairwiseModel
        The model of the instance.
    frame: PredictionFrame
        The prediction.
    totals: Totals
        The scores of the instance, its intercepts and the deviations that move the scores.
    kind: LocalKind
        The kind of the model.
    options: LocalOptions
        The target class, the search, the seed and the recourse options.

    Returns
    -------
    list[Counterfactual]
        At most ``RecourseOptions.plans`` plans, cheapest first. The list ends when a search proves that no other plan
        exists.

    """
    return collect_plans(
        model,
        count=options.recourse.plans,
        find=lambda current: _one_plan(current, frame, totals, kind, options),
        exclude=_exclude,
    )
