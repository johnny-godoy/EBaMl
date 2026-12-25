"""Tests of the plans that the outer bags of the EBM accept, against an enumeration of every plan."""

import copy
import functools
import itertools

import attrs
import numpy as np
import numpy.typing as npt
import pytest

from ebaml.core.custom_types import FeatureValue
from ebaml.core.exceptions import UnsupportedModelError
from ebaml.local.costs import UnitCost, UserCost
from ebaml.local.fact_features import read_features
from ebaml.local.fact_types import LocalOptions
from ebaml.local.facts import compute_local_facts
from ebaml.local.minimality import MinimalityStatus
from ebaml.local.plan_ties import REFIT_SPREAD
from ebaml.local.recourse import RecourseOptions
from ebaml.local.refit_bags import read_refit_bags
from tests.unit.ebaml.conftest import FittedClassifier, instance_of
from tests.unit.ebaml.local.conftest import multiclass_model

NAMES = ("a", "b", "c")
COSTS = {"a": 1.0, "b": 1.5, "c": 2.2}
ROWS = [0, 1, 2, 3, 5, 8, 13, 21]


@functools.cache
def _model() -> FittedClassifier:
    return multiclass_model()


def _bag_scores(bins: tuple[int, ...]) -> npt.NDArray[np.float64]:
    """Add up the scores of the model and of each widened bag, straight from the fitted EBM.

    Returns
    -------
    npt.NDArray[np.float64]
        The model in the first row, then one row for each bag, with one column for each class.

    """
    ebm, _ = _model()
    # the first bin of a term holds the missing values
    model = ebm.intercept_ + sum(ebm.term_scores_[term][bin_index + 1] for term, bin_index in enumerate(bins))
    bags = ebm.bagged_intercept_ + sum(
        ebm.bagged_scores_[term][:, bin_index + 1] for term, bin_index in enumerate(bins)
    )
    return np.vstack([model, model + REFIT_SPREAD * (bags - bags.mean(axis=0))])


def _instance_bins(instance: dict[str, FeatureValue]) -> tuple[int, ...]:
    ebm, _ = _model()
    return tuple(feature.bin_index for feature in read_features(ebm, instance, 0.0))


def _oracle_cost(instance: dict[str, FeatureValue], costs: dict[str, float], target: int | None) -> float | None:
    """Find the least cost of a plan that one rival class wins in the model and in every bag.

    Returns
    -------
    float | None
        The cost, or None if no plan exists.

    """
    ebm, _ = _model()
    current = _instance_bins(instance)
    winner = int(_bag_scores(current)[0].argmax())
    found = []
    for bins in itertools.product(*(range(len(scores) - 2) for scores in ebm.term_scores_)):
        scores = _bag_scores(bins)
        if target is None:
            accepted = any((scores[:, rival] > scores[:, winner]).all() for rival in range(3) if rival != winner)
        else:
            accepted = all((scores[:, target] > scores[:, rival]).all() for rival in range(3) if rival != target)
        if accepted:
            changed = [name for name, old, new in zip(NAMES, current, bins, strict=True) if old != new]
            found.append(sum(costs[name] for name in changed))
    return min(found, default=None)


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("with_target", [True, False])
def test_the_plan_is_the_cheapest_one_that_every_bag_accepts(row: int, *, weighted: bool, with_target: bool) -> None:
    ebm, frame = _model()
    instance = instance_of(frame, row)
    winner = int(_bag_scores(_instance_bins(instance))[0].argmax())
    target = (winner + 1) % 3 if with_target else None
    recourse = RecourseOptions(costs=UserCost(per_feature=COSTS) if weighted else UnitCost(), accepted_by_bags=True)
    options = LocalOptions(
        confidence_level=0.0,
        min_support=0.0,
        target_class=None if target is None else int(ebm.classes_[target]),
        recourse=recourse,
    )
    plans = compute_local_facts(ebm, instance, options).counterfactuals
    expected = _oracle_cost(instance, COSTS if weighted else dict.fromkeys(NAMES, 1.0), target)
    if expected is None:
        assert plans == []
        return
    (plan,) = plans
    assert plan.cost == pytest.approx(expected)
    assert plan.minimality.is_optimal
    bins = list(_instance_bins(instance))
    for change in plan.changes:
        bins[NAMES.index(change.feature)] = change.to_bin
    scores = _bag_scores(tuple(bins))
    assert (scores.argmax(axis=1) == int(np.flatnonzero(ebm.classes_ == plan.new_decision)[0])).all() or target is None


def test_a_plan_that_the_bags_accept_never_costs_less_and_can_cost_more() -> None:
    ebm, frame = _model()
    differences = []
    for row in ROWS:
        costs = [
            plans[0].cost if plans else np.inf
            for accepted_by_bags in (False, True)
            for plans in [
                compute_local_facts(
                    ebm,
                    instance_of(frame, row),
                    LocalOptions(
                        confidence_level=0.0,
                        min_support=0.0,
                        recourse=RecourseOptions(accepted_by_bags=accepted_by_bags),
                    ),
                ).counterfactuals,
            ]
        ]
        differences.append(costs[1] - costs[0])
    assert min(differences) >= 0
    assert max(differences) > 0


def test_the_bags_are_centred_on_the_model_and_widened() -> None:
    ebm, frame = _model()
    features = read_features(ebm, instance_of(frame, 0), 0.0)
    bags = read_refit_bags(ebm, features)
    assert len(bags) == len(ebm.bagged_intercept_)
    for term in range(3):
        stored = ebm.bagged_scores_[term][:, 1:-1]
        scores = np.array([bag.scores[term] for bag in bags])
        assert scores.mean(axis=0) == pytest.approx(ebm.term_scores_[term][1:-1])
        assert np.ptp(scores, axis=0) == pytest.approx(REFIT_SPREAD * np.ptp(stored, axis=0))
    assert np.array([bag.intercepts for bag in bags]).mean(axis=0) == pytest.approx(ebm.intercept_)
    (view, *_) = bags[0].views(features, (0, 1))
    assert view.columns == (0, 1)
    assert not np.any(view.stds)


def test_a_model_with_no_spread_of_bags_is_rejected_with_the_fix() -> None:
    ebm, frame = _model()
    instance = instance_of(frame, 0)
    options = LocalOptions(recourse=RecourseOptions(accepted_by_bags=True))
    one_bag = copy.deepcopy(ebm)
    one_bag.bagged_intercept_ = one_bag.bagged_intercept_[:1]
    no_bags = copy.deepcopy(ebm)
    # interpret types the scores of a term as an array, and a model without bags has none, so set them by name
    vars(no_bags).update(bagged_scores_=[None, *ebm.bagged_scores_[1:]])
    for model in (one_bag, no_bags):
        with pytest.raises(UnsupportedModelError, match="outer_bags=2 or more"):
            compute_local_facts(model, instance, options)
        # the other explanations need no bags
        assert compute_local_facts(model, instance, attrs.evolve(options, recourse=RecourseOptions()))


def test_equal_costs_without_the_bags_keep_the_proof_of_sorting() -> None:
    ebm, frame = _model()
    options = LocalOptions(confidence_level=0.0, min_support=0.0)
    (plan,) = compute_local_facts(ebm, instance_of(frame, 0), options).counterfactuals
    assert plan.minimality is MinimalityStatus.SORTING_PROOF
