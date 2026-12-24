"""Tests of the scores of the features behind a prediction."""

import itertools

import numpy as np
import pytest
from benchmark.comparison.reason_scores import Bounds, PersonScore, Row, Scorer, SetScore, summarize
from benchmark.comparison.tables import Table

from ebaml.core.ebm_classes import ExplainableBoostingClassifier

PERSON: Row = np.array([95.0, 40.0, "pilot"], dtype=object)


def _worst_case_keeps(model: ExplainableBoostingClassifier, fixed: tuple[int, ...]) -> bool:
    """Check every completion of the free features, with one value inside each bin.

    Returns
    -------
    bool
        Whether the model gives one class to all of them.

    """
    values: list[list[float | str]] = []
    for position in range(2):
        cuts = np.asarray(model.bins_[position][0], dtype=float)
        low, high = model.feature_bounds_[position]
        edges = np.concatenate([[low], cuts, [high]])
        values.append(((edges[:-1] + edges[1:]) / 2).tolist())
    values.append(["clerk", "nurse", "pilot"])
    chosen = [[PERSON[position]] if position in fixed else options for position, options in enumerate(values)]
    rows = np.empty((int(np.prod([len(options) for options in chosen])), 3), dtype=object)
    rows[:] = list(itertools.product(*chosen))
    return len(set(model.predict(rows).tolist())) == 1


@pytest.mark.parametrize("fixed", [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])
def test_the_worst_case_agrees_with_every_completion(
    model: ExplainableBoostingClassifier,
    fixed: tuple[int, ...],
) -> None:
    assert Bounds.of(model).keeps_class(PERSON, fixed) == _worst_case_keeps(model, fixed)


def test_the_shortest_prefix_stops_as_soon_as_the_class_is_fixed(
    model: ExplainableBoostingClassifier,
    table: Table,
) -> None:
    scorer = Scorer(model, table, Bounds.of(model))
    prefix = scorer.shortest_prefix(PERSON, [1, 0, 2])
    assert scorer.score(PERSON, prefix).guaranteed
    assert not scorer.score(PERSON, prefix[:-1]).guaranteed


def test_a_guaranteed_set_has_a_precision_of_one(model: ExplainableBoostingClassifier, table: Table) -> None:
    assert Scorer(model, table, Bounds.of(model)).score(PERSON, [0, 1, 2]) == SetScore(3, guaranteed=True, precision=1)


def test_a_ranking_that_starts_with_the_important_feature_is_more_faithful(
    model: ExplainableBoostingClassifier,
    table: Table,
) -> None:
    person = np.array([52.0, 40.0, "clerk"], dtype=object)
    scorer = Scorer(model, table, Bounds.of(model))
    assert scorer.faithfulness(person, [0, 2, 1]) > scorer.faithfulness(person, [1, 2, 0])


def test_the_summary_counts_the_failures_apart_from_the_scores() -> None:
    good = PersonScore(0, SetScore(2, guaranteed=True, precision=1.0), None, None, stable=True, seconds=1.0)
    failed = PersonScore(1, None, None, None, stable=False, seconds=1.0, error="ValueError")
    summary = summarize("d", "m", 3, [good, failed])
    assert summary.errors == 1
    assert summary.size is not None
    assert summary.size.count == 1
