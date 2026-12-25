"""The sufficient reason of a prediction of a model with pair terms: the fewest features that fix the decision.

A set of fixed features is *sufficient* when every margin of the decision stays positive for every choice of the other
features among their plausible atoms. Each score moves ``deviation_weight`` deviations against the decision, as in the
additive case. A pair term makes the worst choice of one feature depend on the others, so no sorting finds the set. The
search alternates between a binary program and a worst case, in the way of a counterexample-guided search:

1. The *master* program chooses the fewest features to fix, so that the margin holds for each completion that the search
   has met. Each such completion is a constraint on the choice, linear in the fixed features and in the pair terms with
   both features fixed.
2. The *worst-case* search takes the fixed features and finds, for each margin, the completion with the lowest margin.
   It eliminates one feature after another (``ebaml.local.pair_elimination``). If the tables of the elimination are too
   large, a binary program finds the completion (``ebaml.local.pair_programs``). If the margin of the completion is not
   positive, the completion is a new constraint of the master program. Otherwise the fixed features are sufficient.

The master program is a relaxation of the question, so its optimum is a lower bound. A set that the worst-case searches
accept, at the optimum of the master program, is the smallest sufficient set. No Lean theorem covers the search, so
each result says so (``docs/pair-programs-proof.md`` states what the proof covers).
"""

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core.exceptions import SearchLimitError
from ebaml.local.binary_program import BinaryProgram, LinearConstraint, ProgramResult
from ebaml.local.counterfactuals import Totals
from ebaml.local.covering_backend import ModelStatus
from ebaml.local.decisions import Margin
from ebaml.local.fact_types import LocalOptions, SufficientReason
from ebaml.local.minimality import MinimalityStatus
from ebaml.local.pair_model import MarginTerms, PairwiseModel, Shifts
from ebaml.local.pair_programs import Layout, atom_coefficients, margin_sum, undominated_atoms
from ebaml.local.pair_search import PairSearch, margin_epsilon, pair_search

# The size of a set count that the rounding up of a bound ignores.
_COUNT_TOLERANCE = 1e-6
# The most rounds of the two programs. A round adds a completion that no earlier round met, and a model of ordinary size
# needs a few rounds, so a search that needs more is stopped with a message.
_MAX_ROUNDS = 200


@attrs.frozen
class _Robust:
    """The numbers of one margin with every score moved against the decision."""

    offset: float
    main: list[npt.NDArray[np.float64]]
    cells: list[npt.NDArray[np.float64]]


@attrs.frozen
class _Cut:
    """A linear function of the fixed features: the margin of a completion."""

    coefficients: dict[int, float]
    constant: float


@attrs.frozen
class Worst:
    """The lowest margin that the completions of a set of fixed features reach."""

    assignment: list[int]
    value: float
    proved: bool


def _robust(terms: MarginTerms, deviation_weight: float) -> _Robust:
    """Move every score of a margin against the decision.

    Returns
    -------
    _Robust
        The offset, and the score of each bin and each cell, lowered by ``deviation_weight`` deviations.

    """
    return _Robust(
        terms.offset,
        [scores - deviation_weight * stds for scores, stds in zip(terms.main, terms.main_stds, strict=True)],
        [scores - deviation_weight * stds for scores, stds in zip(terms.cells, terms.cell_stds, strict=True)],
    )


def _cut(model: PairwiseModel, robust: _Robust, completion: list[int]) -> _Cut:
    """Write the margin of "these features fixed at the instance, the others as in the completion" as a linear function.

    The variable ``f`` is 1 when feature ``f`` is fixed, and the variable ``feature_count + p`` is 1 when both features
    of pair term ``p`` are fixed. The function is exact for every choice of the fixed features.

    Parameters
    ----------
    model: PairwiseModel
        The model.
    robust: _Robust
        The numbers of the margin.
    completion: list[int]
        The atom of each feature when it is free.

    Returns
    -------
    _Cut
        The coefficient of each variable, and the constant.

    """
    feature_count = len(model.features)
    instance = model.instance
    coefficients: dict[int, float] = {}
    constant = robust.offset
    for index, atoms in enumerate(model.atoms):
        kept = float(robust.main[index][atoms.main_bins[instance[index]]])
        free = float(robust.main[index][atoms.main_bins[completion[index]]])
        constant += free
        coefficients[index] = kept - free
    for position, table in enumerate(model.tables):
        kept_cell = table.cell(instance)
        free_cell = table.cell(completion)
        mixed_first = table.cell([*completion[: table.first], instance[table.first], *completion[table.first + 1 :]])
        mixed_second = table.cell([
            *completion[: table.second],
            instance[table.second],
            *completion[table.second + 1 :],
        ])
        both = float(robust.cells[position][kept_cell.row, kept_cell.column])
        first_only = float(robust.cells[position][mixed_first.row, mixed_first.column])
        second_only = float(robust.cells[position][mixed_second.row, mixed_second.column])
        neither = float(robust.cells[position][free_cell.row, free_cell.column])
        constant += neither
        coefficients[table.first] += first_only - neither
        coefficients[table.second] += second_only - neither
        coefficients[feature_count + position] = both - first_only - second_only + neither
    return _Cut(coefficients, constant)


def _master_structure(model: PairwiseModel) -> list[LinearConstraint]:
    """Tie the variable of each pair term to the variables of its two features: it is their product.

    Returns
    -------
    list[LinearConstraint]
        Three inequalities for each pair term.

    """
    feature_count = len(model.features)
    constraints = []
    for position, table in enumerate(model.tables):
        both = feature_count + position
        constraints.extend(
            (
                LinearConstraint([both, table.first], [1.0, -1.0], upper=0.0),
                LinearConstraint([both, table.second], [1.0, -1.0], upper=0.0),
                LinearConstraint([both, table.first, table.second], [1.0, -1.0, -1.0], lower=-1.0),
            ),
        )
    return constraints


def worst_completion(
    model: PairwiseModel,
    terms: MarginTerms,
    fixed: set[int],
    search: PairSearch,
    deviation_weight: float,
) -> Worst:
    """Find the completion of the free features with the lowest margin.

    Parameters
    ----------
    model: PairwiseModel
        The model.
    terms: MarginTerms
        The numbers of the margin.
    fixed: set[int]
        The features fixed at the instance.
    search: PairSearch
        The solver, for a model whose elimination is too large.
    deviation_weight: float
        The number of deviations that each score moves against the decision.

    Returns
    -------
    Worst
        The assignment, its margin as the check in Python reads it, and whether the search showed that no completion has
        a lower margin, or that every margin is positive. The elimination shows it up to the rounding of its sums.

    Raises
    ------
    SearchLimitError
        If the solver ends with no completion.

    """
    shift = -deviation_weight
    domains = []
    for index, atoms in enumerate(model.atoms):
        if index in fixed:
            domains.append(np.array([atoms.instance], dtype=np.intp))
            continue
        candidates = np.flatnonzero(model.plausible(index)).astype(np.intp)
        values = atom_coefficients(model, terms, index, candidates, Shifts(shift, shift))
        domains.append(undominated_atoms(model, index, candidates, values[:, np.newaxis]))
    margins = margin_sum(model, terms, domains, Shifts(shift, shift))
    if margins.fits():
        lowest = [int(atoms[choice]) for atoms, choice in zip(domains, margins.lowest(), strict=True)]
        return Worst(lowest, model.margin(terms, lowest, Shifts(shift, shift)), proved=True)
    layout = Layout.build(model, domains)
    expression = layout.expression(terms, Shifts(shift, shift))
    result = search.solve(layout.program(dict(zip(expression.indices, expression.coefficients, strict=True)), []))
    if result.objective is None:
        msg = (
            f"The search for a sufficient reason found no completion in {search.time_limit} s. Raise the time limit:"
            " LocalOptions(search=MipCover(time_limit=...))."
        )
        raise SearchLimitError(msg)
    assignment = layout.assignment(result.picked)
    value = model.margin(terms, assignment, Shifts(shift, shift))
    optimal = result.status is ModelStatus.OPTIMAL
    # a margin below the lowest bound of the solver proves that no completion reaches it
    positive = result.bound is not None and result.bound + expression.constant > 0
    return Worst(assignment, value, proved=optimal or positive)


def _heuristic_completion(model: PairwiseModel, terms: MarginTerms, deviation_weight: float) -> list[int]:
    """Choose, for each feature, the plausible atom with the lowest score of the main effect, and ignore the pair terms.

    Returns
    -------
    list[int]
        The atom of each feature. It is a first completion for the master program.

    """
    shift = -deviation_weight
    completion = []
    for index, _ in enumerate(model.atoms):
        candidates = np.flatnonzero(model.plausible(index)).astype(np.intp)
        values = atom_coefficients(model, terms, index, candidates, Shifts(shift, shift))
        completion.append(int(candidates[int(np.argmin(values))]))
    return completion


@attrs.frozen
class _Search:
    """The search of one fact: the model, the margins and the cuts that the master program has met."""

    model: PairwiseModel
    terms: list[MarginTerms]
    robust: list[_Robust]
    totals: Totals
    solver: PairSearch
    cuts: list[LinearConstraint] = attrs.field(factory=list)

    @property
    def gap(self) -> float:
        """The least size of a margin that a cut asks for, so that the solver can see ``>``."""
        scale = max(
            [1.0]
            + [abs(item.offset) for item in self.robust]
            + [float(np.abs(array).max()) for item in self.robust for array in (*item.main, *item.cells)],
        )
        return margin_epsilon(scale)

    def add_cut(self, margin_index: int, completion: list[int]) -> None:
        """Add the cut of a completion for one margin, so the master program must make that margin hold for it."""
        cut = _cut(self.model, self.robust[margin_index], completion)
        self.cuts.append(
            LinearConstraint(list(cut.coefficients), list(cut.coefficients.values()), lower=self.gap - cut.constant),
        )

    def master(self) -> ProgramResult:
        """Solve the master program: the fewest fixed features that meet every cut.

        Returns
        -------
        ProgramResult
            The answer. A variable ``f`` below the number of features is 1 when feature ``f` is fixed.

        """
        feature_count = len(self.model.features)
        variable_count = feature_count + len(self.model.tables)
        program = BinaryProgram(
            [1.0 if variable < feature_count else 0.0 for variable in range(variable_count)],
            [*_master_structure(self.model), *self.cuts],
        )
        return self.solver.solve(program)

    def worst(self, fixed: set[int]) -> list[Worst]:
        """Find the worst completion of each margin for a set of fixed features.

        Returns
        -------
        list[Worst]
            One entry for each margin.

        """
        return [
            worst_completion(self.model, term, fixed, self.solver, self.totals.deviation_weight) for term in self.terms
        ]

    def reason(self, fixed: set[int], worst: list[Worst], master: ProgramResult) -> SufficientReason:
        """Write the reason for a set that every worst-case search accepts.

        Parameters
        ----------
        fixed: set[int]
            The fixed features.
        worst: list[Worst]
            The worst completion of each margin.
        master: ProgramResult
            The answer of the master program that chose the set.

        Returns
        -------
        SufficientReason
            The reason. The set is the smallest only if the master program ended with its optimum and every worst-case
            search proved its answer.

        """
        proved = master.status is ModelStatus.OPTIMAL and all(item.proved for item in worst)
        bound = (master.objective if proved else master.bound) or 0.0
        return SufficientReason(
            features=[feature.name for index, feature in enumerate(self.model.features) if index in fixed],
            guaranteed_margin=min(item.value for item in worst),
            minimality=MinimalityStatus.SOLVER_PROOF if proved else MinimalityStatus.UNPROVED,
            lower_bound=int(np.ceil(bound - _COUNT_TOLERANCE)),
        )


def find_pair_reason(
    model: PairwiseModel,
    margins: tuple[Margin, ...],
    totals: Totals,
    options: LocalOptions,
) -> SufficientReason | None:
    """Choose the sufficient reason of a decision for a model with pair terms.

    Parameters
    ----------
    model: PairwiseModel
        The model of the instance.
    margins: tuple[Margin, ...]
        The margins of the decision.
    totals: Totals
        The intercepts, and the number of deviations to move a score by.
    options: LocalOptions
        Uses ``search`` and ``seed``.

    Returns
    -------
    SufficientReason | None
        The reason, or None if even all the features do not guarantee the decision.

    Raises
    ------
    SearchLimitError
        If a solve ends at its time limit with no proof, or the rounds pass their limit.

    """
    terms = [model.terms(margin.offset(totals.intercepts), margin.sign, margin.columns) for margin in margins]
    shift = -totals.deviation_weight
    # fixing every feature leaves the margin of the instance, so a decision that does not hold there has no reason
    if any(model.margin(term, model.instance, Shifts(shift, shift)) <= 0 for term in terms):
        return None
    search = _Search(
        model,
        terms,
        [_robust(term, totals.deviation_weight) for term in terms],
        totals,
        pair_search(options.search, options.seed),
    )
    for index, term in enumerate(terms):
        search.add_cut(index, _heuristic_completion(model, term, totals.deviation_weight))
    for _ in range(_MAX_ROUNDS):
        answer = search.master()
        if answer.status is ModelStatus.INFEASIBLE:
            # the instance margin is positive but below the size that a cut asks for: the check in Python accepts all
            # nosemgrep: ebaml-no-range-len -- the search takes a set of positions
            everyone = set(range(len(model.features)))
            return attrs.evolve(
                search.reason(everyone, search.worst(everyone), answer),
                minimality=MinimalityStatus.FLOAT_NEAR_TIE,
                lower_bound=0,
            )
        if answer.objective is None:
            break
        fixed = {variable for variable in answer.picked if variable < len(model.features)}
        worst = search.worst(fixed)
        broken = [index for index, item in enumerate(worst) if item.value <= 0]
        if not broken:
            return search.reason(fixed, worst, answer)
        for index in broken:
            search.add_cut(index, worst[index].assignment)
    msg = (
        f"The search for a sufficient reason of a model with pair terms did not end in {_MAX_ROUNDS} rounds, or the"
        " master program found no answer. Raise the time limit: LocalOptions(search=MipCover(time_limit=...))."
    )
    raise SearchLimitError(msg)
