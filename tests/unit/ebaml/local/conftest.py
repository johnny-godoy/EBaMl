"""Helpers for the tests of the local explanations.

The first part serves the covering problems: a brute-force oracle and the strategies of Hypothesis. The worst cases
that the strategies draw are half-integers and the gains are integers, so no margin of a drawn problem is zero or tiny,
and the tolerances of the solvers cannot change an answer.

The second part serves the facts: random small EBMs, and an oracle of the local explanations that follows the proof
paper. The oracle computes the explanations from the definitions of ``proofs/papers/local-explanations/paper.typ`` by
enumeration. It reads the inputs of the paper only: the signed scores, the deviations, the plausible bins, the offset
of each margin and the number of deviations. It imports nothing from ``ebaml.local.facts``, so a test that compares
the two fails when the code stops computing what the paper proves (contract 1 of
``.claude/rules/semantic-contracts.md``). If the oracle and the code differ, report the difference. Do not change the
oracle to fit the code.

Every number of a small model is a multiple of a power of two, and the intercepts and the thresholds have offsets that
no sum of scores reaches. A margin of a drawn model is then never zero, and no sum has a rounding error.
"""

import copy
import functools
import itertools
import math
import statistics
from collections.abc import Callable, Collection, Mapping, Sequence

import attrs
import numpy as np
import pytest
from hypothesis import strategies as st

from ebaml.core.custom_types import FeatureValue
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.graphs.ebm_graph import EBMGraph
from ebaml.graphs.model_structure import Pairwise, model_structure
from ebaml.local import counterfactuals as counterfactuals_module
from ebaml.local import fact_features as fact_features_module
from ebaml.local import facts as facts_module
from ebaml.local.binary_program import BinaryProgram, ProgramResult
from ebaml.local.counterfactuals import Totals
from ebaml.local.covering_backend import CoveringModel, ModelResult, ModelStatus, SolveSettings
from ebaml.local.covering_problem import Choice, Cover, CoveringProblem
from ebaml.local.fact_features import read_main_effects
from ebaml.local.fact_types import Counterfactual, LocalOptions
from ebaml.local.local_kinds import LocalKind, Outcome, PredictionFrame
from ebaml.local.minimality import MinimalityStatus
from ebaml.local.ortools_backend import OrToolsBackend
from ebaml.local.pair_model import PairwiseModel, read_pairwise
from ebaml.local.recourse import Levels, RangeMatch, RecourseOptions, ValueRange
from tests.unit.ebaml.conftest import (
    FitOptions,
    FittedClassifier,
    FittedRegressor,
    PandasFrame,
    fake_model,
    frame_of_columns,
    frame_of_matrix,
    frame_of_rows,
)

# the parts of a problem: the worst case of each margin, and groups[group][alternative][margin]
type ProblemParts = tuple[list[float], list[list[list[float]]]]

WORST: st.SearchStrategy[float] = st.integers(min_value=-12, max_value=2).map(lambda whole: whole + 0.5)
GAIN: st.SearchStrategy[float] = st.integers(min_value=0, max_value=8).map(float)
SIGNED_GAIN: st.SearchStrategy[float] = st.integers(min_value=-4, max_value=8).map(float)
ELEMENT_COUNT = 5


@st.composite
def problem_parts(
    draw: st.DrawFn,
    *,
    max_groups: int = 6,
    max_alternatives: int = 3,
    signed: bool = True,
) -> ProblemParts:
    """Draw the parts of a covering problem.

    Hypothesis draws lists, not the attrs class, because beartype samples with ``random`` when it checks a class.

    Returns
    -------
    ProblemParts
        The worst cases and the groups.

    """
    margin_count = draw(st.integers(min_value=1, max_value=3))
    group_count = draw(st.integers(min_value=1, max_value=max_groups))
    gain = SIGNED_GAIN if signed else GAIN
    worst = [draw(WORST) for _ in range(margin_count)]
    groups = [
        [
            [draw(gain) for _ in range(margin_count)]
            for _ in range(draw(st.integers(min_value=1, max_value=max_alternatives)))
        ]
        for _ in range(group_count)
    ]
    return worst, groups


def oracle_size(problem: CoveringProblem) -> int | None:
    """Try every choice of at most one alternative from each group, by size.

    Returns
    -------
    int | None
        The fewest picks of a sufficient set, or None if no set is sufficient.

    """
    group_count = len(problem.groups)
    for size in range(group_count + 1):
        for chosen_groups in itertools.combinations(range(group_count), size):
            alternative_counts = [len(problem.groups[group]) for group in chosen_groups]
            ranges = [range(alternative_count) for alternative_count in alternative_counts]
            for alternatives in itertools.product(*ranges):
                choices = list(itertools.starmap(Choice, zip(chosen_groups, alternatives, strict=True)))
                if problem.sufficient(choices):
                    return size
    return None


def check_result(problem: CoveringProblem, cover: Cover) -> None:
    """Check the invariants of every result: one pick per group at most, sufficient, and a true guaranteed margin."""
    groups = [choice.group for choice in cover.choices]
    assert len(groups) == len(set(groups))
    assert problem.sufficient(cover.choices)
    assert cover.guaranteed_margin == min(problem.margins(cover.choices))
    assert cover.guaranteed_margin > 0
    assert cover.lower_bound <= len(cover.choices)


@st.composite
def set_covers(draw: st.DrawFn) -> list[frozenset[int]]:
    """Draw a family of sets over the elements ``0`` to ``ELEMENT_COUNT - 1``.

    Returns
    -------
    list[frozenset[int]]
        The elements of each set.

    """
    set_count = draw(st.integers(min_value=1, max_value=7))
    return [draw(st.frozensets(st.integers(min_value=0, max_value=ELEMENT_COUNT - 1))) for _ in range(set_count)]


def set_cover_problem(sets: Sequence[frozenset[int]]) -> CoveringProblem:
    """Build the problem of the reduction of Theorem 7 of ``proofs/EBaMlProofs/LocalExplanations/Hardness.lean``.

    A margin for each element with the worst case -1/2, and a group for each set with the gain 1 for its elements. A
    sufficient set is then a cover.

    Returns
    -------
    CoveringProblem
        The problem.

    """
    return CoveringProblem(
        [-0.5] * ELEMENT_COUNT,
        [[[1.0 if element in members else 0.0 for element in range(ELEMENT_COUNT)]] for members in sets],
    )


def partition_problem(numbers: Sequence[int], signs: Sequence[int]) -> CoveringProblem:
    """Build the problem of the reduction of Theorem 33 of ``proofs/EBaMlProofs/LocalExplanations/FixedMargins.lean``.

    Each margin has a sign, and each number has two groups: one with the number, and one with zero. A sufficient set of
    at most ``len(numbers)`` groups exists iff some of the numbers add up to half of the sum, if the sum is even.

    Returns
    -------
    CoveringProblem
        The problem.

    """
    count, bound, half = len(numbers), max(1, *numbers), sum(numbers) // 2
    return CoveringProblem(
        [0.5 - (count * bound + sign * half) for sign in signs],
        [[[float(bound + sign * number) for sign in signs]] for number in [*numbers, *[0] * count]],
    )


def has_half(numbers: Sequence[int]) -> bool:
    """Search for some of the numbers that add up to half of the sum, by brute force.

    Returns
    -------
    bool
        True if such numbers exist.

    """
    subsets = itertools.chain.from_iterable(itertools.combinations(numbers, size) for size in range(len(numbers) + 1))
    return any(2 * sum(chosen) == sum(numbers) for chosen in subsets)


def smallest_cover(sets: Sequence[frozenset[int]]) -> int | None:
    """Return the fewest sets that cover every element, by brute force.

    Returns
    -------
    int | None
        The size, or None if no cover exists.

    """
    covers = [
        size
        for size in range(len(sets) + 1)
        for chosen in itertools.combinations(sets, size)
        if set().union(*chosen) >= set(range(ELEMENT_COUNT))
    ]
    return min(covers) if covers else None


def random_problem(seed: int, feature_count: int, margin_count: int) -> CoveringProblem:
    """Draw a monotone problem with real gains, too large for the oracle.

    Returns
    -------
    CoveringProblem
        One group for each feature, and worst cases that need a part of the gains.

    """
    random_generator = np.random.default_rng(seed)
    gains = random_generator.uniform(0, 1, size=(feature_count, margin_count)).round(3)
    worst = -gains.sum(axis=0) * random_generator.uniform(0.2, 0.4, size=margin_count)
    return CoveringProblem(worst.tolist(), [[row.tolist()] for row in gains])


@attrs.define
class ScriptedBackend:
    """A ``MipBackend`` that answers the LP with the real backend, and the integer models from a script.

    ``answer`` gets the model of each integer call and returns the result. It obeys the contract: a status, and picks
    only with a solution.
    """

    answer: Callable[[CoveringModel], ModelResult] | None = None
    lp: ModelResult | None = None
    calls: list[tuple[CoveringModel, SolveSettings]] = attrs.field(factory=list)

    def solve(self, model: CoveringModel, settings: SolveSettings) -> ModelResult:
        """Answer one model.

        Returns
        -------
        ModelResult
            The scripted answer, or the answer of ``OrToolsBackend`` when there is no script for the model.

        """
        if not model.integer:
            return self.lp if self.lp is not None else OrToolsBackend().solve(model, settings)
        self.calls.append((model, settings))
        if self.answer is not None:
            return self.answer(model)
        return OrToolsBackend().solve(model, settings)


@attrs.define
class ScriptedPrograms:
    """A ``ProgramBackend`` that records each program and answers from a script, or with the real backend.

    ``answer`` gets the number of the call and the program, and returns the result, or ``None`` to ask the real
    backend. A scripted result obeys the contract: a status, and picks only with a solution.
    """

    answer: Callable[[int, BinaryProgram], ProgramResult | None] = lambda _call, _program: None
    calls: list[tuple[BinaryProgram, SolveSettings]] = attrs.field(factory=list)

    @staticmethod
    def solve(model: CoveringModel, settings: SolveSettings) -> ModelResult:
        """Answer a covering model with the real backend, so that ``MipCover`` accepts this object.

        Returns
        -------
        ModelResult
            The answer of ``OrToolsBackend``.

        """
        return OrToolsBackend().solve(model, settings)

    def solve_program(self, program: BinaryProgram, settings: SolveSettings) -> ProgramResult:
        """Answer one program.

        Returns
        -------
        ProgramResult
            The scripted answer, or the answer of ``OrToolsBackend``.

        """
        self.calls.append((program, settings))
        scripted = self.answer(len(self.calls) - 1, program)
        return scripted if scripted is not None else OrToolsBackend().solve_program(program, settings)


# An LP that ends with no solution, so that the lower bound of a solver is the trivial one.
NO_LP: ModelResult = ModelResult(ModelStatus.NO_SOLUTION)

# The greedy picks {2}, then {0} and {1}, and its removal pass keeps all three. The LP bound is 2, and {1, 3} is the
# only set of size 2, so a solver must do better than the greedy.
GREEDY_IS_NOT_OPTIMAL: CoveringProblem = CoveringProblem(
    [-1.5, -2.5, -3.5],
    [[[2.0, 2.0, 0.0]], [[2.0, 0.0, 2.0]], [[1.0, 2.0, 3.0]], [[0.0, 3.0, 3.0]]],
)
# The greedy finds no set, because the first pick breaks the second margin. {0, 1} is the only set.
GREEDY_FINDS_NOTHING: CoveringProblem = CoveringProblem([-1.5, 0.5], [[[3.0, -5.0]], [[0.0, 5.0]]])


type FittedModel = ExplainableBoostingClassifier | ExplainableBoostingRegressor
type Templates = Mapping[tuple[str, tuple[int, ...]], FittedModel]

MODEL_KINDS: tuple[str, ...] = ("binary", "multiclass", "regressor")
# the number of bins of each feature: 2 to 4 features with 2 to 4 bins
MODEL_SHAPES: tuple[tuple[int, ...], ...] = ((2, 3), (3, 2, 4), (2, 3, 4, 3))
CLASS_COUNT = 3
CONFIDENCE_LEVELS: tuple[float, ...] = (0.0, 0.5, 0.95)
# no share of a drawn weight equals one of these, so no bin is on the edge of the support rule
MIN_SUPPORTS: tuple[float, ...] = (0.0, 0.07, 0.23)

_SCORE: st.SearchStrategy[float] = st.integers(min_value=-8, max_value=8).map(lambda quarters: quarters / 4)
_DEVIATION: st.SearchStrategy[float] = st.integers(min_value=0, max_value=4).map(lambda eighths: eighths / 8)
_WEIGHT: st.SearchStrategy[float] = st.integers(min_value=1, max_value=20).map(float)


def feature_name(feature_index: int) -> str:
    """Name a feature of a small model: the even features are nominal, the odd ones continuous.

    Returns
    -------
    str
        The name.

    """
    return f"n{feature_index}" if feature_index % 2 == 0 else f"x{feature_index}"


def bin_value(feature_index: int, bin_index: int) -> FeatureValue:
    """Return a value of a feature that falls in a bin.

    Returns
    -------
    FeatureValue
        The category of a nominal feature, or a number inside the bin of a continuous feature.

    """
    return f"c{bin_index}" if feature_index % 2 == 0 else float(bin_index)


def model_row(bins: Sequence[int]) -> dict[str, FeatureValue]:
    """Return the input of a small model whose features fall in the given bins.

    Returns
    -------
    dict[str, FeatureValue]
        The value of each feature, by name.

    """
    return {feature_name(index): bin_value(index, bin_index) for index, bin_index in enumerate(bins)}


@attrs.frozen
class SmallModel:
    """The numbers of one small EBM and of one instance.

    Attributes
    ----------
    kind: str
        One of ``MODEL_KINDS``.
    scores: list[list[list[float]]]
        ``scores[feature][bin][output]``: the score of each bin for each output of the model.
    deviations: list[list[list[float]]]
        The standard deviation of each score, in the same layout.
    weights: list[list[float]]
        The training weight of each bin of each feature.
    intercepts: list[float]
        The intercept of each output.
    instance_bins: list[int]
        The bin of the instance for each feature.

    """

    kind: str
    scores: list[list[list[float]]]
    deviations: list[list[list[float]]]
    weights: list[list[float]]
    intercepts: list[float]
    instance_bins: list[int]

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of bins of each feature."""
        return tuple(len(feature_weights) for feature_weights in self.weights)

    @property
    def instance(self) -> dict[str, FeatureValue]:
        """The instance, as ``compute_local_facts`` takes it."""
        return model_row(self.instance_bins)

    def output_scores(self, bins: Sequence[int]) -> list[float]:
        """Add up the score of each output for an input, from the drawn numbers.

        Returns
        -------
        list[float]
            The intercept plus the scores of the bins, for each output.

        """
        return [
            intercept + sum(self.scores[feature][bin_index][output] for feature, bin_index in enumerate(bins))
            for output, intercept in enumerate(self.intercepts)
        ]


@st.composite
def small_models(draw: st.DrawFn, kind: str) -> SmallModel:
    """Draw a small model of one kind, with an instance.

    Returns
    -------
    SmallModel
        The model.

    """
    shape = draw(st.sampled_from(MODEL_SHAPES))
    output_count = CLASS_COUNT if kind == "multiclass" else 1

    def table(value: st.SearchStrategy[float]) -> list[list[list[float]]]:
        return [[[draw(value) for _ in range(output_count)] for _ in range(bin_count)] for bin_count in shape]

    return SmallModel(
        kind=kind,
        scores=table(_SCORE),
        deviations=table(_DEVIATION),
        weights=[[draw(_WEIGHT) for _ in range(bin_count)] for bin_count in shape],
        # the offsets differ by 1/16 or 2/16 between two outputs, and a sum of scores is a multiple of 1/4
        intercepts=[draw(_SCORE) + (output + 1) / 16 for output in range(output_count)],
        instance_bins=[draw(st.integers(min_value=0, max_value=bin_count - 1)) for bin_count in shape],
    )


# The limits of the question of a regressor: none for "above the intercept", one for a threshold, two for an interval.
# The offsets 1/32 and 3/32 keep each limit apart from every predicted value, which is a multiple of 1/4 plus 1/16.
LIMITS: st.SearchStrategy[tuple[float, ...]] = st.one_of(
    st.just(()),
    st.integers(min_value=-12, max_value=12).map(lambda quarters: (quarters / 4 + 1 / 32,)),
    st.tuples(st.integers(min_value=-12, max_value=8), st.integers(min_value=0, max_value=8)).map(
        lambda low_and_width: (low_and_width[0] / 4 + 1 / 32, sum(low_and_width) / 4 + 3 / 32),
    ),
)


@st.composite
def model_cases(draw: st.DrawFn) -> tuple[SmallModel, tuple[float, ...]]:
    """Draw a small model of any kind, with the limits of its question.

    Returns
    -------
    tuple[SmallModel, tuple[float, ...]]
        The model, and the limits of the question of a regressor. Another kind has no limits.

    """
    kind = draw(st.sampled_from(MODEL_KINDS))
    return draw(small_models(kind)), draw(LIMITS) if kind == "regressor" else ()


def template_data(shape: Sequence[int]) -> PandasFrame:
    """Build the training data of a template: every combination of the bins, three times.

    Returns
    -------
    PandasFrame
        One column for each feature.

    """
    rows = list(itertools.product(*(range(bin_count) for bin_count in shape))) * 3
    return frame_of_rows([model_row(row) for row in rows])


def fit_template(fit_ebm: Callable[..., FittedModel], kind: str, shape: Sequence[int]) -> FittedModel:
    """Fit the EBM of one kind and shape. ``build_ebm`` then replaces its numbers.

    Returns
    -------
    FittedModel
        The fitted model.

    """
    data = template_data(shape)
    random_generator = np.random.default_rng(len(shape))
    targets = {
        "binary": random_generator.integers(0, 2, len(data)),
        "multiclass": random_generator.integers(0, CLASS_COUNT, len(data)),
        "regressor": random_generator.normal(size=len(data)),
    }
    return fit_ebm(
        data,
        targets[kind],
        interactions=0,
        random_state=0,
        options=FitOptions(regression=kind == "regressor"),
    )


@pytest.fixture(scope="session")
def small_templates(fit_ebm: Callable[..., FittedModel]) -> dict[tuple[str, tuple[int, ...]], FittedModel]:
    """Fit one EBM for each kind and shape of the strategy of small models.

    Returns
    -------
    dict[tuple[str, tuple[int, ...]], FittedModel]
        The fitted model of each kind and shape.

    """
    return {
        (kind, shape): fit_template(fit_ebm, kind, shape)
        for kind, shape in itertools.product(MODEL_KINDS, MODEL_SHAPES)
    }


def build_ebm(templates: Templates, model: SmallModel) -> FittedModel:
    """Build the EBM of a small model: a copy of the template with the drawn numbers.

    Returns
    -------
    FittedModel
        The EBM. Its ``decision_function`` or ``predict`` gives ``model.output_scores``.

    """
    ebm = copy.deepcopy(templates[model.kind, model.shape])
    single_output = model.kind != "multiclass"
    for term, (scores, deviations, weights) in enumerate(
        zip(model.scores, model.deviations, model.weights, strict=True),
    ):
        # the first and the last entry of each array are the bins of a missing and of an unseen value
        ebm.term_scores_[term][1:-1] = np.array(scores)[:, 0] if single_output else np.array(scores)
        ebm.standard_deviations_[term][1:-1] = np.array(deviations)[:, 0] if single_output else np.array(deviations)
        ebm.bin_weights_[term][1:-1] = weights
    # interpret types the intercept of a regressor as a number and of a classifier as an array, so set it by name
    vars(ebm).update(intercept_=model.intercepts[0] if model.kind == "regressor" else np.array(model.intercepts))
    return ebm


def model_scores(ebm: FittedModel, rows: Sequence[Mapping[str, FeatureValue]]) -> np.ndarray:
    """Ask the EBM for the score of each output, for some inputs.

    Returns
    -------
    np.ndarray
        One row for each input and one column for each output.

    """
    frame = frame_of_rows(rows)
    scores = ebm.predict(frame) if isinstance(ebm, ExplainableBoostingRegressor) else ebm.decision_function(frame)
    return np.asarray(scores, dtype=float).reshape(len(rows), -1)


def decision_key(model: SmallModel, bins: Sequence[int], limits: Sequence[float] = ()) -> tuple[bool, ...] | int:
    """Name the decision of a small model for an input, from the drawn numbers.

    Returns
    -------
    tuple[bool, ...] | int
        The winning class of a multiclass classifier. Otherwise, for each limit, whether the score is above it: the
        limit zero for a binary classifier, and the intercept for a regressor without limits.

    """
    totals = model.output_scores(bins)
    if model.kind == "multiclass":
        return max(range(CLASS_COUNT), key=lambda output: totals[output])
    default_limit = 0.0 if model.kind == "binary" else model.intercepts[0]
    return tuple(totals[0] > limit for limit in limits or (default_limit,))


def exact_share(model: SmallModel, known: Sequence[int], limits: Sequence[float] = ()) -> float:
    """Count the completions that keep the decision of the instance, weighted by the training weight of each bin.

    The known features keep the bin of the instance. Every bin of an unknown feature counts, with its share of the
    weight of the feature, and the features are independent.

    Returns
    -------
    float
        The exact share that the count-completions steps estimate.

    """
    kept = decision_key(model, model.instance_bins, limits)
    unknown = [feature for feature, _ in enumerate(model.weights) if feature not in known]
    share = 0.0
    for bins in itertools.product(*(range(model.shape[feature]) for feature in unknown)):
        completion = list(model.instance_bins)
        probability = 1.0
        for feature, bin_index in zip(unknown, bins, strict=True):
            completion[feature] = bin_index
            probability *= model.weights[feature][bin_index] / sum(model.weights[feature])
        if decision_key(model, completion, limits) == kept:
            share += probability
    return share


def deviation_count(confidence_level: float) -> float:
    """Return the number of deviations of a confidence level, as the paper defines it.

    Returns
    -------
    float
        The two-sided quantile of the normal distribution.

    """
    return statistics.NormalDist().inv_cdf((1 + confidence_level) / 2)


def plausible_bins(weights: Sequence[float], *, continuous: bool, min_support: float, instance_bin: int) -> list[int]:
    """List the plausible bins of a feature, by the rule of ``LocalOptions.min_support``.

    A category needs the share ``min_support`` of the training weight. A continuous feature loses the lowest and the
    highest ``min_support`` of the weight. The bin of the instance is always plausible.

    Returns
    -------
    list[int]
        The bins.

    """
    total = sum(weights)
    plausible = {instance_bin}
    weight_below = 0.0
    for bin_index, weight in enumerate(weights):
        weight_up_to = weight_below + weight
        if continuous:
            enough = weight_up_to > min_support * total and weight_below < (1 - min_support) * total
        else:
            enough = weight >= min_support * total
        if enough:
            plausible.add(bin_index)
        weight_below = weight_up_to
    return sorted(plausible)


@attrs.frozen
class OracleMargin:
    """One margin of a decision, in the notation of the paper. The decision holds while every margin is positive.

    Attributes
    ----------
    offset: float
        The part of the margin that no feature changes: the signed intercept, minus the signed threshold.
    signed_scores: list[list[float]]
        ``signed_scores[feature][bin]``: the term of each bin in the margin.
    deviations: list[list[float]]
        The standard deviation of each term.

    """

    offset: float
    signed_scores: list[list[float]]
    deviations: list[list[float]]


@attrs.frozen
class OracleProblem:
    """The inputs of the paper for one instance.

    Attributes
    ----------
    margins: list[OracleMargin]
        The margins of the decision.
    plausible: list[list[int]]
        The plausible bins of each feature.
    instance_bins: list[int]
        The bin of the instance for each feature.
    deviation_count: float
        The number of deviations that a score moves against a claim.
    reachable: list[list[int]]
        The end bins of each feature for the counterfactual (Definition 2 of the paper): the allowed plausible bins and
        the bin of the instance. With no recourse options, the plausible bins.

    """

    margins: list[OracleMargin]
    plausible: list[list[int]]
    instance_bins: list[int]
    deviation_count: float
    reachable: list[list[int]] = attrs.field(
        default=attrs.Factory(lambda problem: problem.plausible, takes_self=True),
    )

    @property
    def feature_count(self) -> int:
        """The number of features."""
        return len(self.instance_bins)

    def _term(self, margin: OracleMargin, feature: int, bin_index: int, direction: int) -> float:
        moved = direction * self.deviation_count * margin.deviations[feature][bin_index]
        return margin.signed_scores[feature][bin_index] + moved

    def robust_margin(self, margin: OracleMargin, change: Mapping[int, int]) -> float:
        """Return the robust margin of a change: each changed feature has the pessimistic score of its new bin.

        Returns
        -------
        float
            The margin. The change flips the decision when it is below zero.

        """
        unchanged = sum(
            margin.signed_scores[feature][bin_index]
            for feature, bin_index in enumerate(self.instance_bins)
            if feature not in change
        )
        return margin.offset + unchanged + sum(self._term(margin, feature, new, 1) for feature, new in change.items())

    def flips(self, features: Sequence[int]) -> bool:
        """Tell whether some change of exactly these features makes one margin fail.

        Returns
        -------
        bool
            True if a choice of end bins gives a robust margin below zero.

        """
        choices = itertools.product(*(self.reachable[feature] for feature in features))
        return any(
            self.robust_margin(margin, dict(zip(features, bins, strict=True))) < 0
            for bins, margin in itertools.product(choices, self.margins)
        )

    def cheapest_flip(
        self,
        costs: Sequence[float],
        max_changes: int | None,
        excluded: Collection[tuple[int, int]] = (),
    ) -> float | None:
        """Return the lowest cost of a change that flips the decision, by the definitions of the recourse paper.

        Each changed feature moves to an end bin other than the bin of the instance, and costs ``costs[feature]``. The
        search tries every set of at most ``max_changes`` features and every choice of their end bins, except the
        excluded pairs of a feature and a bin (the picks of earlier plans, Theorem 3 of the recourse paper).

        Returns
        -------
        float | None
            The lowest cost, or None if no change within the cap flips the decision.

        """
        best = None
        largest = self.feature_count if max_changes is None else min(max_changes, self.feature_count)
        for size in range(1, largest + 1):
            for features in itertools.combinations(range(self.feature_count), size):
                ends = [
                    [
                        bin_index
                        for bin_index in self.reachable[feature]
                        if bin_index != self.instance_bins[feature] and (feature, bin_index) not in excluded
                    ]
                    for feature in features
                ]
                flips = any(
                    self.robust_margin(margin, dict(zip(features, bins, strict=True))) < 0
                    for bins, margin in itertools.product(itertools.product(*ends), self.margins)
                )
                cost = sum(costs[feature] for feature in features)
                if flips and (best is None or cost < best):
                    best = cost
        return best

    def worst_case_margin(self, fixed: Sequence[int]) -> float:
        """Return the lowest guaranteed margin over every completion of the free features and every margin.

        Returns
        -------
        float
            The margin. The fixed features are sufficient when it is above zero.

        """
        free = [feature for feature in range(self.feature_count) if feature not in fixed]
        lowest = []
        for margin in self.margins:
            known = sum(self._term(margin, feature, self.instance_bins[feature], -1) for feature in fixed)
            completions = itertools.product(*(self.plausible[feature] for feature in free))
            lowest.append(
                margin.offset
                + known
                + min(
                    sum(
                        self._term(margin, feature, bin_index, -1)
                        for feature, bin_index in zip(free, bins, strict=True)
                    )
                    for bins in completions
                ),
            )
        return min(lowest)

    def _smallest(self, accepts: Callable[[Sequence[int]], bool], first_size: int) -> int | None:
        for size in range(first_size, self.feature_count + 1):
            if any(accepts(features) for features in itertools.combinations(range(self.feature_count), size)):
                return size
        return None

    def smallest_flip(self) -> int | None:
        """Return the fewest features of a change that flips the decision.

        Returns
        -------
        int | None
            The size, or None if no change flips the decision.

        """
        return self._smallest(self.flips, 1)

    def smallest_sufficient(self) -> int | None:
        """Return the fewest fixed features that keep the decision for every completion.

        Returns
        -------
        int | None
            The size, or None if not even all the features are sufficient.

        """
        return self._smallest(lambda features: self.worst_case_margin(features) > 0, 0)


def _signed(model: SmallModel, sign: int, threshold: float) -> OracleMargin:
    return OracleMargin(
        offset=sign * (model.intercepts[0] - threshold),
        signed_scores=[[sign * outputs[0] for outputs in feature] for feature in model.scores],
        deviations=[[outputs[0] for outputs in feature] for feature in model.deviations],
    )


def oracle_margins(model: SmallModel, limits: Sequence[float] = ()) -> list[OracleMargin]:
    """Write the margins of the decision of a small model, by the definitions of the paper.

    Parameters
    ----------
    model: SmallModel
        The model and the instance.
    limits: Sequence[float]
        For a regressor, the limits of the question: none for "above the intercept", one for a threshold, two for an
        interval.

    Returns
    -------
    list[OracleMargin]
        One margin for a binary classifier and for a side of a threshold, two for "inside an interval", and one for
        each rival class of a multiclass classifier.

    """
    totals = model.output_scores(model.instance_bins)
    if model.kind == "multiclass":
        winner = max(range(CLASS_COUNT), key=lambda output: totals[output])
        return [
            OracleMargin(
                offset=model.intercepts[winner] - model.intercepts[rival],
                signed_scores=[[outputs[winner] - outputs[rival] for outputs in feature] for feature in model.scores],
                deviations=[[outputs[winner] + outputs[rival] for outputs in feature] for feature in model.deviations],
            )
            for rival in range(CLASS_COUNT)
            if rival != winner
        ]
    if model.kind == "binary":
        return [_signed(model, 1 if totals[0] > 0 else -1, 0.0)]
    low, high = (limits[0], limits[-1]) if limits else (model.intercepts[0], model.intercepts[0])
    if totals[0] <= low:
        return [_signed(model, -1, low)]
    if totals[0] > high:
        return [_signed(model, 1, high)]
    return [_signed(model, 1, low), _signed(model, -1, high)]


def bin_range(bin_index: int, bin_count: int) -> tuple[float, float]:
    """Return the values of a bin of a continuous feature of a small model.

    The values of the training data are the integers from 0 to ``bin_count - 1``, so ``interpret`` cuts at the
    half-integers, and the first and the last bin end at the lowest and the highest value.

    Returns
    -------
    tuple[float, float]
        The low and the high end of the bin.

    """
    low = 0.0 if bin_index == 0 else bin_index - 0.5
    high = bin_count - 1.0 if bin_index == bin_count - 1 else bin_index + 0.5
    return low, high


def allowed_bins(feature_index: int, bin_count: int, values: ValueRange | Levels) -> set[int]:
    """List the bins that allowed values give, by the definitions of ``RangeMatch`` and ``Levels``.

    A range allows a bin with some values in it (overlap), or with all of its values in it (inside). Levels allow the
    bins of their categories.

    Returns
    -------
    set[int]
        The allowed bins, before the rule of the plausible bins.

    """
    if feature_index % 2 == 0:
        assert isinstance(values, Levels)
        return {bin_index for bin_index in range(bin_count) if f"c{bin_index}" in values.levels}
    assert isinstance(values, ValueRange)
    bins = set()
    for bin_index in range(bin_count):
        low, high = bin_range(bin_index, bin_count)
        if values.match == "overlap":
            allowed = low <= values.high and high > values.low
        else:
            allowed = low >= values.low and high <= values.high
        if allowed:
            bins.add(bin_index)
    return bins


def reachable_bins(model: SmallModel, plausible: Sequence[Sequence[int]], recourse: RecourseOptions) -> list[list[int]]:
    """List the end bins of each feature for the counterfactual, by Definition 2 of the paper.

    An immutable feature ends in the bin of the instance only. A feature with allowed values ends in an allowed
    plausible bin or in the bin of the instance. Another feature ends in any plausible bin.

    Returns
    -------
    list[list[int]]
        The end bins of each feature.

    """
    reachable = []
    for index, (bins, instance_bin) in enumerate(zip(plausible, model.instance_bins, strict=True)):
        name = feature_name(index)
        if name in recourse.immutable:
            reachable.append([instance_bin])
        elif name in recourse.allowed:
            allowed = allowed_bins(index, model.shape[index], recourse.allowed[name]) & set(bins)
            reachable.append(sorted(allowed | {instance_bin}))
        else:
            reachable.append(list(bins))
    return reachable


def oracle_problem(
    model: SmallModel,
    *,
    confidence_level: float,
    min_support: float,
    limits: Sequence[float] = (),
    recourse: RecourseOptions | None = None,
) -> OracleProblem:
    """Build the inputs of the paper for a small model and the options of the facts.

    Returns
    -------
    OracleProblem
        The margins, the plausible bins, the end bins of the counterfactual, the instance and the number of deviations.

    """
    plausible = [
        plausible_bins(weights, continuous=index % 2 == 1, min_support=min_support, instance_bin=instance_bin)
        for index, (weights, instance_bin) in enumerate(zip(model.weights, model.instance_bins, strict=True))
    ]
    return OracleProblem(
        margins=oracle_margins(model, limits),
        plausible=plausible,
        instance_bins=model.instance_bins,
        deviation_count=deviation_count(confidence_level),
        reachable=reachable_bins(model, plausible, recourse or RecourseOptions()),
    )


# the limits of one feature: ("free",), ("immutable",), ("levels", categories) or ("range", low, high, match)
type RecourseSpec = tuple[str, ...] | tuple[str, list[str]] | tuple[str, float, float, str]


@st.composite
def recourse_specs(draw: st.DrawFn, shape: Sequence[int]) -> list[RecourseSpec]:
    """Draw the limits of each feature of a small model: free, immutable, or with allowed values.

    Hypothesis draws plain values, not the attrs classes, because beartype samples with ``random`` when it checks a
    class. ``recourse_from_specs`` builds the options. The ends of a range are on a grid of quarters plus or minus an
    eighth, so they never fall on a cut of the bins, which is a half-integer.

    Returns
    -------
    list[RecourseSpec]
        The limits of each feature.

    """
    specs: list[RecourseSpec] = []
    for index, bin_count in enumerate(shape):
        role = draw(st.sampled_from(["free", "immutable", "allowed"]))
        if role != "allowed":
            specs.append((role,))
        elif index % 2 == 0:
            categories = [f"c{bin_index}" for bin_index in range(bin_count)]
            specs.append(("levels", draw(st.lists(st.sampled_from(categories), min_size=1, unique=True))))
        else:
            ends = sorted(draw(st.lists(st.integers(min_value=-1, max_value=4 * bin_count), min_size=2, max_size=2)))
            match = draw(st.sampled_from([match.value for match in RangeMatch]))
            specs.append(("range", ends[0] / 4 - 1 / 8, ends[1] / 4 + 1 / 8, match))
    return specs


def recourse_from_specs(specs: Sequence[RecourseSpec]) -> RecourseOptions:
    """Build the recourse options of a small model from the drawn limits of each feature.

    Returns
    -------
    RecourseOptions
        The options.

    """
    immutable = []
    allowed: dict[str, ValueRange | Levels] = {}
    for index, spec in enumerate(specs):
        name = feature_name(index)
        match spec:
            case ("immutable",):
                immutable.append(name)
            case ("levels", list() as levels):
                allowed[name] = Levels(levels)
            case ("range", float() as low, float() as high, str() as match):
                allowed[name] = ValueRange(low=low, high=high, match=match)
            case _:
                pass
    return RecourseOptions(immutable=immutable, allowed=allowed)


# the helpers that the tests of several modules of the local explanations share
CATEGORIES = ["p", "q", "r"]


NAMES = ["f0", "f1", "f2"]


@pytest.fixture(scope="module")
def categorical_ebm(
    fit_ebm: Callable[..., ExplainableBoostingClassifier],
) -> FittedClassifier:
    rng = np.random.default_rng(1)
    data = frame_of_columns({name: rng.choice(CATEGORIES, 900) for name in NAMES})
    effect = data["f0"].map({"p": 1.5, "q": 0.0, "r": -1.5}) + data["f1"].map({"p": 0.5, "q": 0.0, "r": -0.5})
    effect += data["f2"].map({"p": 0.2, "q": 0.0, "r": -0.2}) + rng.normal(size=900) * 0.3
    target = (effect > 0).astype(int)
    return fit_ebm(data, target, interactions=0, random_state=0), data


def scored_feature(
    scores: list[float],
    bin_index: int,
    *,
    std: float = 0.0,
    plausible: list[bool] | None = None,
) -> fact_features_module.Feature:
    graph = EBMGraph(
        "f",
        "nominal",
        [str(bin_index) for bin_index, _ in enumerate(scores)],
        scores,
        [std] * len(scores),
    )
    weights = np.ones(len(scores))
    return fact_features_module.Feature(
        "f",
        graph,
        weights,
        bin_index,
        "v",
        np.array(plausible or [True] * len(scores)),
    )


def probability_after(margin: float, _replaced: Sequence[tuple[fact_features_module.Feature, int]]) -> Outcome:
    """Return the other class, with its probability from the log-odds margin of the class that holds.

    Returns
    -------
    Outcome
        The other class and its probability.

    """
    return Outcome("other", 1 / (1 + math.exp(margin)))


def one_margin_counterfactual(
    features: Sequence[fact_features_module.Feature],
    intercept: float,
    sign: int,
    deviation_weight: float,
    *,
    after: Callable[[float, Sequence[tuple[fact_features_module.Feature, int]]], Outcome],
) -> Counterfactual | None:
    """Find the counterfactual of a decision with one margin: kernel K3, then the counterfactual of its answer.

    Returns
    -------
    Counterfactual | None
        The counterfactual, certified as the answer of K3 is, or None if no change flips the margin.

    """
    answer = counterfactuals_module._change_search(features, intercept, sign, deviation_weight)
    return counterfactuals_module._counterfactual(features, answer, intercept, sign, after=after)


@functools.cache
def multiclass_model() -> FittedClassifier:
    """Fit a three-class model on a small grid, so that each feature has few bins and a search can try every one.

    Returns
    -------
    FittedClassifier
        The model and its training data.

    """
    rng = np.random.default_rng(0)
    frame = frame_of_matrix(rng.integers(0, 4, size=(240, 3)).astype(float), ["a", "b", "c"])
    target = (frame["a"] + frame["b"] + rng.integers(0, 2, 240) > 3).astype(int) + (frame["c"] > 2).astype(int)
    model = ExplainableBoostingClassifier(interactions=0, random_state=0).fit(frame, target)
    return model, frame


def sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


# build a feature with categories name0, name1, ... and the instance in bin ``bin_index``
def hand(  # ruff: ignore[too-many-parameters] -- keyword-only options of a test helper, each one set by few tests
    name: str,
    scores: list[float],
    bin_index: int = 0,
    *,
    stds: list[float] | None = None,
    weights: list[float] | None = None,
    plausible: list[bool] | None = None,
) -> fact_features_module.Feature:
    x_vals = [f"{name}{bin_index}" for bin_index, _ in enumerate(scores)]
    graph = EBMGraph(name, "nominal", x_vals, scores, stds or [0.0] * len(scores))
    return fact_features_module.Feature(
        name,
        graph,
        np.array(weights or [1.0] * len(scores)),
        bin_index,
        x_vals[bin_index],
        np.array(plausible or [True] * len(scores)),
    )


def model_features(
    *,
    term_features: list[tuple[int, ...]],
    classes: list[str],
    link: str = "logit",
) -> ExplainableBoostingClassifier:
    names = ["a", "b"]
    return fake_model(
        feature_names_in_=names,
        term_features_=term_features,
        term_names_=[" & ".join(names[index] for index in term) for term in term_features],
        term_scores_=[np.ones((3,) * len(term)) for term in term_features],
        classes_=np.array(classes),
        link_=link,
    )


type FeatureParts = tuple[list[float], list[float], list[bool], int]


@st.composite
def feature_parts(draw: st.DrawFn) -> FeatureParts:
    n_bins = draw(st.integers(min_value=2, max_value=3))
    scores = draw(st.lists(st.floats(min_value=-3, max_value=3), min_size=n_bins, max_size=n_bins))
    stds = draw(st.lists(st.floats(min_value=0, max_value=1), min_size=n_bins, max_size=n_bins))
    bin_index = draw(st.integers(min_value=0, max_value=n_bins - 1))
    plausible = draw(st.lists(st.booleans(), min_size=n_bins, max_size=n_bins))
    plausible[bin_index] = True  # _features always offers the bin of the instance
    return scores, stds, plausible, bin_index


def build(parts: Sequence[FeatureParts]) -> list[fact_features_module.Feature]:
    features = []
    for index, (scores, stds, plausible, bin_index) in enumerate(parts):
        name = f"f{index}"
        graph = EBMGraph(name, "nominal", [str(bin_index) for bin_index, _ in enumerate(scores)], scores, stds)
        features.append(
            fact_features_module.Feature(
                name,
                graph,
                np.ones(len(scores)),
                bin_index,
                str(bin_index),
                np.array(plausible),
            ),
        )
    return features


def sign_of(features: Sequence[fact_features_module.Feature], intercept: float) -> int:
    # a logit of 0 is the negative class, as in compute_local_facts
    return 1 if intercept + sum(f.current for f in features) > 0 else -1


# the properties recompute a sum in another order than the code, so they allow for the float error of that sum
TOLERANCE = 1e-9


FEATURES: st.SearchStrategy[list[FeatureParts]] = st.lists(feature_parts(), min_size=1, max_size=4)


INTERCEPT: st.SearchStrategy[float] = st.floats(min_value=-2, max_value=2)


Z: st.SearchStrategy[float] = st.floats(min_value=0, max_value=2.5)


@pytest.fixture(scope="module")
def categorical_regressor(
    fit_ebm: Callable[..., ExplainableBoostingClassifier | ExplainableBoostingRegressor],
) -> FittedRegressor:
    rng = np.random.default_rng(2)
    data = frame_of_columns({name: rng.choice(CATEGORIES, 900) for name in NAMES})
    target = data["f0"].map({"p": 3.0, "q": 0.0, "r": -3.0}) + data["f1"].map({"p": 1.0, "q": 0.0, "r": -1.0})
    target += data["f2"].map({"p": 0.4, "q": 0.0, "r": -0.4}) + rng.normal(size=900) * 0.2
    ebm = fit_ebm(data, target, interactions=0, random_state=0, options=FitOptions(regression=True))
    assert isinstance(ebm, ExplainableBoostingRegressor)
    return ebm, data


SORTING: MinimalityStatus = MinimalityStatus.SORTING_PROOF


AT_BOUND: MinimalityStatus = MinimalityStatus.AT_LOWER_BOUND


UNPROVED: MinimalityStatus = MinimalityStatus.UNPROVED


@attrs.frozen
class PairCase:
    """The inputs of the searches of a model with pair terms, built as ``compute_pair_facts`` builds them."""

    model: PairwiseModel
    frame: PredictionFrame
    totals: Totals
    kind: LocalKind
    options: LocalOptions


def pair_case(
    ebm: FittedModel,
    instance: Mapping[str, FeatureValue],
    options: LocalOptions | None = None,
) -> PairCase:
    """Read the pair model of an instance and its prediction.

    Returns
    -------
    PairCase
        The model, the prediction, the totals, the kind and the options.

    """
    options = options or LocalOptions(confidence_level=0, min_support=0)
    deviation_weight = statistics.NormalDist().inv_cdf((1 + options.confidence_level) / 2)
    features = options.recourse.restrict(read_main_effects(ebm, instance, options.min_support))
    structure = model_structure(ebm)
    assert isinstance(structure, Pairwise)
    model = read_pairwise(ebm, structure, features)
    kind = facts_module._local_kind(ebm)
    current = model.output_scores(model.instance)
    frame = kind.frame(
        current.scores,
        current.stds,
        intercepts=model.intercepts,
        confidence_level=options.confidence_level,
        decision=options.decision,
    )
    return PairCase(model, frame, Totals(current.scores, model.intercepts, deviation_weight), kind, options)


# few bins keep the number of atoms small, so that a test can enumerate them
FEW_BINS = FitOptions(outer_bags=2, max_bins=6, max_interaction_bins=4)
PAIR_INSTANCE: dict[str, float] = {"a": 0.5, "b": -0.5, "c": 0.0}


@pytest.fixture(scope="session")
def pair_ebm(fit_ebm: Callable[..., FittedModel]) -> ExplainableBoostingClassifier:
    """Fit a binary classifier with two pair terms, with few bins so that each search is quick.

    Returns
    -------
    ExplainableBoostingClassifier
        The model. Its pair terms are ``a & b`` and ``b & c``.

    """
    rng = np.random.default_rng(1)
    frame = frame_of_matrix(rng.normal(size=(500, 3)), list("abc"))
    target = ((frame["a"] * frame["b"] > 0) ^ (frame["c"] > 0.5)).astype(int)
    ebm = fit_ebm(frame, target, interactions=2, random_state=1, options=FEW_BINS)
    assert isinstance(ebm, ExplainableBoostingClassifier)
    return ebm
