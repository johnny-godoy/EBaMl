"""The counterfactual of a prediction: the fewest changes that flip the decision, or reach a target class."""

import itertools
from collections.abc import Callable, Sequence

import attrs
import numpy as np

from ebaml.core import kernels
from ebaml.local.costs import check_costs
from ebaml.local.covering_problem import Cover, CoveringProblem
from ebaml.local.decisions import Margin
from ebaml.local.fact_features import Feature, bin_label
from ebaml.local.fact_types import Change, Counterfactual, LocalOptions
from ebaml.local.local_kinds import LocalKind, Outcome, PredictionFrame
from ebaml.local.minimality import MinimalityStatus
from ebaml.local.plan_ties import REFIT_DEVIATIONS, settle_ties
from ebaml.local.refit_bags import RefitBag


def _change_search(
    features: Sequence[Feature],
    intercept: float,
    sign: int,
    deviation_weight: float,
) -> kernels.ThresholdAnswer:
    """Run kernel K3 for one margin: the features with the largest possible drop in favour of the outcome.

    Parameters
    ----------
    features : Sequence[Feature]
        The features, as the margin sees them.
    intercept : float
        The intercept of the model minus the threshold of the decision.
    sign : int
        ``1`` if the decision says that the score is high, ``-1`` otherwise.
    deviation_weight : float
        Standard deviations to move the scores by.

    Returns
    -------
    kernels.ThresholdAnswer
        The order of the features, the bin of each, the number of changes and the flag of the certificate.

    """
    return kernels.threshold_search(
        kernels.ThresholdProblem(
            features=[kernels.ThresholdFeature(f.scores, f.stds, f.reachable, f.bin_index) for f in features],
            sign=sign,
            deviation_weight=deviation_weight,
            offset=intercept,
            towards_outcome=False,
            first=1,
        ),
    )


def _counterfactual(
    features: Sequence[Feature],
    answer: kernels.ThresholdAnswer,
    intercept: float,
    sign: int,
    *,
    after: Callable[[float, Sequence[tuple[Feature, int]]], Outcome],
) -> Counterfactual | None:
    """Build the counterfactual of one margin from the answer of kernel K3.

    Parameters
    ----------
    features : Sequence[Feature]
        The features, as the margin sees them.
    answer : kernels.ThresholdAnswer
        The answer of kernel K3 for the margin (``_change_search``). For a decision with several margins, its flag is
        the flag of kernel K5: the answer of every margin is certified. Its flag of the proved range covers every
        margin too.
    intercept : float
        The intercept of the model minus the threshold of the decision.
    sign : int
        ``1`` if the decision says that the score is high, ``-1`` otherwise.
    after : Callable[[float, Sequence[tuple[Feature, int]]], Outcome]
        The decision and the output of the model after the changes, from the margin after the changes and from each
        changed feature with the bin that it takes.

    Returns
    -------
    Counterfactual | None
        The changes, or None if the answer has none. A certified answer has the status ``SORTING_PROOF``. Else a tested
        sum was too close to its threshold to decide its side, and the counterfactual has the status
        ``FLOAT_NEAR_TIE`` and the cost lower bound zero. An input outside the proved range gives the status
        ``INPUT_OUTSIDE_PROVED_RANGE`` and the cost lower bound zero.

    """
    if answer.count is None:
        return None
    changes = [(features[index], answer.bins[index]) for index in answer.order[: answer.count]]
    margin = sign * intercept + sum(sign * f.current for f in features)
    new_margin = margin + sign * sum(float(f.scores[best]) - f.current for f, best in changes)
    outcome = after(new_margin, changes)
    # a certified answer in the proved range is the minimum, as rust_minimum and smallest_inside or smallest_class
    # prove; otherwise no bound but the trivial one holds
    minimality = MinimalityStatus.of_kernel(
        certified=answer.certified,
        in_proved_range=answer.in_proved_range,
        proved=MinimalityStatus.SORTING_PROOF,
    )
    return Counterfactual(
        changes=[
            Change(f.name, f.label, bin_label(f.graph.x_vals[best]), float(f.scores[best]) - f.current, best)
            for f, best in changes
        ],
        new_decision=outcome.decision,
        new_output=outcome.output,
        minimality=minimality,
        cost=float(len(changes)),
        cost_lower_bound=float(len(changes)) if minimality.is_optimal else 0.0,
    )


def _smallest_counterfactual(
    features: Sequence[Feature],
    frame: PredictionFrame,
    scores: Sequence[float],
    intercepts: Sequence[float],
    deviation_weight: float,
) -> Counterfactual | None:
    """Find the fewest changes after which one margin of the decision fails.

    The decision fails when one margin fails, so the answer is the smallest of the answers for each margin, the first
    one on a tie. Kernel K3 finds the answer of each margin, and kernel K5 (``ebaml.core.kernels.smallest_margin``)
    chooses the margin.

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    frame : PredictionFrame
        The decision, with its margins.
    scores : Sequence[float]
        The score of each output of the model for the instance.
    intercepts : Sequence[float]
        The intercept of each output of the model.
    deviation_weight : float
        Standard deviations to move the scores by.

    Returns
    -------
    Counterfactual | None
        The counterfactual with the fewest changes, or None if no margin can fail.

    """
    margins = frame.side.margins
    views = [[feature.against(margin.columns) for feature in features] for margin in margins]
    answers = [
        _change_search(view, margin.offset(intercepts), margin.sign, deviation_weight)
        for view, margin in zip(views, margins, strict=True)
    ]
    choice = kernels.smallest_margin(answers)
    if choice.margin is None:
        return None
    margin = margins[choice.margin]

    def after(_new_margin: float, replaced: Sequence[tuple[Feature, int]]) -> Outcome:
        new_scores = np.array(scores, dtype=float)
        for feature, bin_index in replaced:
            new_scores += feature.outputs(bin_index) - feature.outputs(feature.bin_index)
        return frame.after(margin, new_scores.tolist())

    return _counterfactual(
        views[choice.margin],
        attrs.evolve(answers[choice.margin], certified=choice.certified, in_proved_range=choice.in_proved_range),
        margin.offset(intercepts),
        margin.sign,
        after=after,
    )


@attrs.frozen
class _Alternatives:
    """The bins that one feature can move to, and how much each bin raises each margin of a target class."""

    bins: list[int]
    gains: list[list[float]]


def _margin_alternatives(
    views: Sequence[Feature],
    margin: Margin,
    totals: "Totals",
    *,
    towards_outcome: bool,
) -> kernels.MarginAlternatives:
    """Run kernel K6 on the reachable bins of the features of one margin.

    Returns
    -------
    kernels.MarginAlternatives
        The worst case of the margin and the gain of each reachable bin other than the bin of the instance.

    """
    return kernels.alternative_gains(
        kernels.AlternativeProblem(
            features=[
                kernels.ThresholdFeature(view.scores, view.stds, view.reachable, view.bin_index) for view in views
            ],
            sign=margin.sign,
            deviation_weight=totals.deviation_weight,
            offset=margin.offset(totals.intercepts),
            towards_outcome=towards_outcome,
        ),
    )


def _margin_tables(
    features: Sequence[Feature],
    margins: Sequence[Margin],
    totals: "Totals",
    *,
    towards_outcome: bool,
) -> list[kernels.MarginAlternatives]:
    """Make the table of each margin for the model, and one more for each bag that must accept the plan too.

    Returns
    -------
    list[kernels.MarginAlternatives]
        The tables of the model, then those of the bags. All of them list the same bins.

    """
    models = [(None, totals), *((bag, attrs.evolve(totals, intercepts=bag.intercepts)) for bag in totals.bags)]
    return [
        _margin_alternatives(
            [feature.against(margin.columns) for feature in features]
            if bag is None
            else bag.views(features, margin.columns),
            margin,
            model_totals,
            towards_outcome=towards_outcome,
        )
        for (bag, model_totals), margin in itertools.product(models, margins)
    ]


def _alternatives(features: Sequence[Feature], gains: Sequence[Sequence[float]]) -> list[_Alternatives]:
    """List the bins that each feature can reach, other than the bin of the instance, with their gains for each margin.

    Kernel K6 lists the gains of each margin feature by feature and bin by bin (``_margin_alternatives``). A gain can be
    negative: a bin that lowers one margin can still be part of the smallest set.

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    gains : Sequence[Sequence[float]]
        The gains of kernel K6 for each margin.

    Returns
    -------
    list[_Alternatives]
        The bins of each feature and, for each bin, its gain for each margin.

    """
    alternatives = []
    # one conversion of the whole table is much faster than one for each bin
    rows: list[list[float]] = np.column_stack([
        np.asarray(margin_gains, dtype=float) for margin_gains in gains
    ]).tolist()
    first = 0
    for feature in features:
        reachable = np.flatnonzero(feature.reachable)
        bins: list[int] = reachable[reachable != feature.bin_index].tolist()
        alternatives.append(_Alternatives(bins, rows[first : first + len(bins)]))
        first += len(bins)
    return alternatives


@attrs.frozen
class Totals:
    """The score and the intercept of each output of the model for the instance, and the ``deviation_weight``.

    ``deviation_weight`` is the number of standard deviations that the confidence level gives. ``bags`` holds the bags
    that must accept each plan too (``RecourseOptions.accepted_by_bags``). Each one adds a margin to the covering
    problem, so ``LocalOptions.search`` then finds the plan with equal costs too.
    """

    scores: list[float]
    intercepts: list[float]
    deviation_weight: float
    bags: Sequence[RefitBag] = ()


def _target_counterfactual(
    features: Sequence[Feature],
    frame: PredictionFrame,
    margins: Sequence[Margin],
    totals: Totals,
    search: "_Search",
) -> Counterfactual | None:
    """Find the fewest changes, or the cheapest plan, after which every margin of the target class holds.

    Each feature is a group, and each of its plausible bins other than the bin of the instance is an alternative. A set
    of changes moves each changed feature to one bin. ``options.search`` solves this covering problem over every choice
    of bins.

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    frame : PredictionFrame
        The prediction.
    margins : Sequence[Margin]
        The margins of the target class against every other class.
    totals : Totals
        The scores and the intercepts of the instance, and the standard deviations to move the scores by.
    search : _Search
        Uses ``search`` and ``seed`` of the options, the costs of the bins when they are not all equal, and the cap.

    Returns
    -------
    Counterfactual | None
        The changes, or None if the search proves that no choice of bins makes every margin hold.

    """
    target, _ = margins[0].columns or (0, 0)

    def table_problem(totals: Totals) -> _TableProblem:
        tables = _margin_tables(features, margins, totals, towards_outcome=True)
        alternatives = _alternatives(features, [table.gains for table in tables])
        return _TableProblem(alternatives, search.problem([table.worst for table in tables], alternatives))

    solved = _solve(table_problem, totals, search)
    if solved is None:
        return None
    problem, alternatives, cover = solved.table.problem, solved.table.alternatives, solved.cover
    changed = [
        (features[choice.group], alternatives[choice.group].bins[choice.alternative]) for choice in cover.choices
    ]
    new_scores = np.array(totals.scores, dtype=float)
    for feature, bin_index in changed:
        new_scores += feature.outputs(bin_index) - feature.outputs(feature.bin_index)
    outcome = frame.after(margins[0], new_scores.tolist())
    return Counterfactual(
        changes=[
            Change(
                feature.name,
                feature.label,
                bin_label(feature.graph.x_vals[bin_index]),
                float(
                    (feature.outputs(bin_index) - feature.outputs(feature.bin_index))[target]
                    - (feature.outputs(bin_index) - feature.outputs(feature.bin_index))[frame.column],
                ),
                bin_index,
            )
            for feature, bin_index in changed
        ],
        new_decision=outcome.decision,
        new_output=outcome.output,
        minimality=cover.minimality,
        cost=problem.cost(cover.choices),
        cost_lower_bound=_cost_lower_bound(problem, cover),
    )


@attrs.frozen
class _Limits:
    """The costs of the bins of each feature, ``None`` when every reachable change costs the same, and the cap.

    ``unit`` is the cost of one change when every reachable change costs the same, and ``1`` otherwise.
    """

    costs: list[list[float]] | None
    max_changes: int | None
    unit: float = 1.0


@attrs.frozen
class _Search:
    """The options of the search and the limits that the recourse options give."""

    options: LocalOptions
    limits: _Limits

    def problem(self, worst: Sequence[float], alternatives: Sequence["_Alternatives"]) -> CoveringProblem:
        """Build the covering problem of the alternatives, with their costs and the cap.

        Returns
        -------
        CoveringProblem
            The problem.

        """
        costs = self.limits.costs
        return CoveringProblem(
            worst,
            [feature_alternatives.gains for feature_alternatives in alternatives],
            costs=None if costs is None else _alternative_costs(alternatives, costs),
            max_changes=self.limits.max_changes,
        )


@attrs.frozen
class _TableProblem:
    """The covering problem of the margins at one ``deviation_weight``, and the bin of each of its alternatives."""

    alternatives: list[_Alternatives]
    problem: CoveringProblem


@attrs.frozen
class _Solved:
    """A covering problem and its answer."""

    table: _TableProblem
    cover: Cover


def _solve(table_problem: Callable[[Totals], _TableProblem], totals: Totals, search: _Search) -> _Solved | None:
    """Solve the covering problem of a plan, and choose among equally cheap plans the one that a new fit supports best.

    Returns
    -------
    _Solved | None
        The problem and the plan, or None if the search proves that no plan exists.

    """
    table = table_problem(totals)
    cover = search.options.search.solve(table.problem, seed=search.options.seed)
    if cover is None:
        return None
    steady = table_problem(attrs.evolve(totals, deviation_weight=REFIT_DEVIATIONS)).problem
    return _Solved(table, settle_ties(table.problem, steady, cover))


def _alternative_costs(alternatives: Sequence[_Alternatives], costs: Sequence[Sequence[float]]) -> list[list[float]]:
    return [
        [costs[index][bin_index] for bin_index in feature_alternatives.bins]
        for index, feature_alternatives in enumerate(alternatives)
    ]


def _cheapest_flip(
    features: Sequence[Feature],
    frame: PredictionFrame,
    totals: Totals,
    search: _Search,
) -> Counterfactual | None:
    """Find the cheapest plan after which one margin of the decision fails, with ``options.search``.

    Each margin is a covering problem with one margin. The answer is the cheapest of the plans of the margins.

    Returns
    -------
    Counterfactual | None
        The cheapest plan, or None if the search proves that no plan within the cap flips a margin.

    """
    found = []
    for margin in frame.side.margins:
        views = [feature.against(margin.columns) for feature in features]

        def table_problem(
            totals: Totals,
            views: Sequence[Feature] = views,
            margin: Margin = margin,
        ) -> _TableProblem:
            tables = _margin_tables(views, [margin], totals, towards_outcome=False)
            alternatives = _alternatives(views, [table.gains for table in tables])
            return _TableProblem(alternatives, search.problem([table.worst for table in tables], alternatives))

        solved = _solve(table_problem, totals, search)
        if solved is None:
            continue
        problem, alternatives, cover = solved.table.problem, solved.table.alternatives, solved.cover
        changed = [
            (views[choice.group], alternatives[choice.group].bins[choice.alternative]) for choice in cover.choices
        ]
        new_scores = np.array(totals.scores, dtype=float)
        for view, bin_index in changed:
            new_scores += view.outputs(bin_index) - view.outputs(view.bin_index)
        outcome = frame.after(margin, new_scores.tolist())
        found.append(
            Counterfactual(
                changes=[
                    Change(
                        view.name,
                        view.label,
                        bin_label(view.graph.x_vals[bin_index]),
                        float(view.scores[bin_index]) - view.current,
                        bin_index,
                    )
                    for view, bin_index in changed
                ],
                new_decision=outcome.decision,
                new_output=outcome.output,
                minimality=cover.minimality,
                cost=problem.cost(cover.choices),
                cost_lower_bound=_cost_lower_bound(problem, cover),
            ),
        )
    return min(found, key=lambda counterfactual: counterfactual.cost, default=None)


def _limits(features: Sequence[Feature], costs: list[list[float]], max_changes: int | None) -> _Limits:
    """Find out if every change that a plan can use costs the same, and add the cap.

    Returns
    -------
    _Limits
        The limits.

    """
    reachable: set[float] = set()
    for feature, feature_costs in zip(features, costs, strict=True):
        others = np.asarray(feature.reachable, dtype=bool).copy()
        others[feature.bin_index] = False
        reachable.update(np.asarray(feature_costs, dtype=float)[others].tolist())
    if len(reachable) <= 1:
        return _Limits(None, max_changes, next(iter(reachable), 1.0))
    return _Limits(costs, max_changes)


def _cost_lower_bound(problem: CoveringProblem, cover: Cover) -> float:
    """Return a cost that no plan beats: the cost of an optimal plan, else the size bound times the cheapest pick.

    Every plan has at least ``cover.lower_bound`` picks, and each pick costs at least the cheapest alternative. Lemmas 4
    and 5 of ``proofs/papers/recourse/paper.typ`` prove the bound. Kernel K10 computes the product, rounded once.

    Returns
    -------
    float
        The bound.

    """
    if cover.minimality.is_optimal:
        return problem.cost(cover.choices)
    cheapest = min((cost for costs in problem.costs for cost in costs), default=1.0) if problem.costs else 1.0
    return kernels.cost_bound(float(cover.lower_bound), cheapest)


def exclude_used_bins(features: Sequence[Feature], plan: Counterfactual) -> list[Feature]:
    """Remove from the reachable bins each pair of a feature and a bin that a plan uses, as the code of GAM Coach does.

    Returns
    -------
    list[Feature]
        The features, whose reachable bins leave out the bins of the plan.

    """
    used: dict[str, list[int]] = {}
    for change in plan.changes:
        used.setdefault(change.feature, []).append(change.to_bin)
    excluded = []
    for feature in features:
        if feature.name not in used:
            excluded.append(feature)
            continue
        excluded.append(attrs.evolve(feature, reachable=kernels.exclude_bins(feature.reachable, used[feature.name])))
    return excluded


def _one_plan(
    features: Sequence[Feature],
    frame: PredictionFrame,
    totals: Totals,
    kind: LocalKind,
    search: _Search,
) -> Counterfactual | None:
    """Find one plan: the target class if there is one, else a flip, with equal costs or not.

    Returns
    -------
    Counterfactual | None
        The plan, or None if no plan exists under the options.

    """
    options, limits = search.options, search.limits
    if options.target_class is not None:
        margins = kind.target_margins(options.target_class, frame)
        found = _target_counterfactual(features, frame, margins, totals, search)
    elif limits.costs is None and not totals.bags:
        found = _smallest_counterfactual(features, frame, totals.scores, totals.intercepts, totals.deviation_weight)
        # every plan has at least the changes that sorting finds (Theorem 4 of the recourse paper), so a cap below
        # them proves that no plan exists
        if found is not None and limits.max_changes is not None and len(found.changes) > limits.max_changes:
            found = None
    else:
        found = _cheapest_flip(features, frame, totals, search)
    if found is None:
        return None
    return attrs.evolve(
        found,
        cost=found.cost * limits.unit,
        cost_lower_bound=kernels.cost_bound(found.cost_lower_bound, limits.unit),
    )


def choose_counterfactuals(
    features: Sequence[Feature],
    frame: PredictionFrame,
    totals: Totals,
    *,
    kind: LocalKind,
    options: LocalOptions,
) -> list[Counterfactual]:
    """Find the plans that the options ask for: the target class if there is one, else a flip.

    With equal costs, a plan is the fewest changes, which sorting finds exactly. With other costs, it is the cheapest
    plan, which ``options.search`` finds. ``RecourseOptions.max_changes`` caps the number of changes. Each plan after
    the first is the cheapest plan that uses no pair of a feature and a bin of an earlier plan (Theorem 3 of
    ``proofs/papers/recourse/paper.typ``).

    Parameters
    ----------
    features : Sequence[Feature]
        The features.
    frame : PredictionFrame
        The prediction.
    totals : Totals
        The scores and the intercepts of the instance, and the standard deviations to move the scores by.
    kind : LocalKind
        The kind of the model.
    options : LocalOptions
        Uses ``target_class``, ``search``, ``seed`` and ``recourse``.

    Returns
    -------
    list[Counterfactual]
        Up to ``RecourseOptions.plans`` plans, in the order found, so their costs do not go down. The list stops at the
        first search that proves that no further plan exists.

    """
    # a plan leaves out bins and changes no cost, so one call of the strategy serves every plan
    costs = options.recourse.costs.costs(features)
    check_costs(features, costs)
    return collect_plans(
        list(features),
        count=options.recourse.plans,
        find=lambda current: _one_plan(
            current,
            frame,
            totals,
            kind,
            _Search(options, _limits(current, costs, options.recourse.max_changes)),
        ),
        exclude=exclude_used_bins,
    )


def collect_plans[State](
    start: State,
    *,
    count: int,
    find: Callable[[State], Counterfactual | None],
    exclude: Callable[[State, Counterfactual], State],
) -> list[Counterfactual]:
    """Find up to ``count`` plans, each one with the bins of the earlier plans left out.

    Parameters
    ----------
    start: State
        The features, or the model, that the first plan searches.
    count: int
        The most plans to find (``RecourseOptions.plans``).
    find: Callable[[State], Counterfactual | None]
        Finds the cheapest plan of a state, or ``None`` if none exists.
    exclude: Callable[[State, Counterfactual], State]
        Leaves the bins of a plan out of a state.

    Returns
    -------
    list[Counterfactual]
        The plans, in the order found. The list stops at the first search that finds none.

    """
    plans: list[Counterfactual] = []
    current = start
    for _ in range(count):
        plan = find(current)
        if plan is None:
            break
        plans.append(plan)
        current = exclude(current, plan)
    return plans
