"""Tests of the order of the reveals and of the completion shares of a model with pair terms."""

import itertools

import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.local.fact_types import LocalOptions
from ebaml.local.pair_completions import reveal_pair_order, sample_pair_completions
from ebaml.local.pair_model import PairwiseModel, Shifts
from ebaml.local.pair_reasons import worst_completion
from ebaml.local.pair_search import pair_search
from tests.unit.ebaml.local.conftest import PAIR_INSTANCE, PairCase, pair_case

OPTIONS = LocalOptions(confidence_level=0, min_support=0, n_samples=20_000, max_steps=3)


# Return the chance of each atom: its bin by the training weight, then an atom of the bin with equal chance.
def _atom_chances(model: PairwiseModel, feature_index: int) -> np.ndarray:
    weights = np.asarray(model.features[feature_index].weights, dtype=float)
    main_bins = model.atoms[feature_index].main_bins
    atoms_in_bin = np.bincount(main_bins, minlength=len(weights))
    chances: np.ndarray = (weights / weights.sum())[main_bins] / atoms_in_bin[main_bins]
    return chances

    # Sum the chance of each completion that keeps the decision, by enumeration.


def _exact_share(case: PairCase, known: set[int]) -> float:
    model = case.model
    margins = case.frame.side.margins
    terms = [model.terms(margin.offset(case.totals.intercepts), 1, margin.columns) for margin in margins]
    feature_count = len(model.features)
    chances = [_atom_chances(model, index) for index in range(feature_count)]
    sizes = [len(chance) for chance in chances]
    share = 0.0
    domains = [[model.instance[index]] if index in known else range(sizes[index]) for index in range(feature_count)]
    for assignment in itertools.product(*domains):
        holds = all(
            (model.margin(term, list(assignment), Shifts(0.0, 0.0)) > 0) == (margin.sign == 1)
            for margin, term in zip(margins, terms, strict=True)
        )
        if holds:
            share += float(
                np.prod([chances[index][atom] for index, atom in enumerate(assignment) if index not in known]),
            )
    return share


def test_each_completion_share_estimates_the_exact_weighted_count(pair_ebm: ExplainableBoostingClassifier) -> None:
    case = pair_case(pair_ebm, PAIR_INSTANCE, OPTIONS)
    steps = sample_pair_completions(case.model, [1, 0, 2], case.frame.side.margins, case.totals, OPTIONS)
    assert [step.fixed for step in steps] == [[], ["b"], ["b", "a"], ["b", "a", "c"]]
    for step, known in zip(steps, [set(), {1}, {1, 0}, {1, 0, 2}], strict=True):
        assert step.share == pytest.approx(_exact_share(case, known), abs=0.02)
    assert steps[-1].share == pytest.approx(1.0)


def test_the_steps_stop_at_the_limit_of_the_options(pair_ebm: ExplainableBoostingClassifier) -> None:
    options = LocalOptions(confidence_level=0, min_support=0, n_samples=200, max_steps=1)
    case = pair_case(pair_ebm, PAIR_INSTANCE, options)
    steps = sample_pair_completions(case.model, [2, 1, 0], case.frame.side.margins, case.totals, options)
    assert [step.fixed for step in steps] == [[], ["c"]]


def test_the_same_seed_draws_the_same_completions(pair_ebm: ExplainableBoostingClassifier) -> None:
    case = pair_case(pair_ebm, PAIR_INSTANCE, OPTIONS)
    args = (case.model, [0, 1, 2], case.frame.side.margins, case.totals, OPTIONS)
    assert sample_pair_completions(*args) == sample_pair_completions(*args)


def test_the_first_feature_to_reveal_raises_the_worst_case_most(pair_ebm: ExplainableBoostingClassifier) -> None:
    case = pair_case(pair_ebm, PAIR_INSTANCE)
    model = case.model
    margin = case.frame.side.margins[0]
    terms = model.terms(margin.offset(model.intercepts), margin.sign, margin.columns)
    search = pair_search(case.options.search, 0)
    order = reveal_pair_order(model, [terms], search, 0.0)
    base = worst_completion(model, terms, set(), search, 0.0).value
    feature_count = len(model.features)
    gains = [worst_completion(model, terms, {index}, search, 0.0).value - base for index in range(feature_count)]
    assert sorted(order) == [0, 1, 2]
    assert [gains[index] for index in order] == sorted(gains, reverse=True)
