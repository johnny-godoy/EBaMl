"""Tests of the facts of a model with pair terms, against an exhaustive search over the atoms of its bins.

The oracle reads the fitted EBM only through its public methods (``decision_function`` and the cuts of ``bins_``). It
enumerates one value for each atom, the interval between two cuts of any term of a feature, so it shares no code with
the integer programs (contract 1 of ``.claude/rules/semantic-contracts.md``).
"""

import itertools
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pytest

from ebaml.core.custom_types import FeatureValue
from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.local import facts as facts_module
from ebaml.local.fact_types import LocalFacts, LocalOptions, SufficientReason
from ebaml.local.minimality import MinimalityStatus
from tests.unit.ebaml.conftest import PandasFrame, frame_of_columns, frame_of_matrix
from tests.unit.ebaml.local.conftest import FEW_BINS

FEATURES = list("abc")
SEEDS = [0, 1]
INSTANCE_ROWS = list(range(6))
CORNERS = list(itertools.product([-2.0, 0.0, 2.0], repeat=3))


# Return one value for each atom of a feature: a value inside each interval of its cuts, or each category.
def _representatives(levels: Sequence[Mapping[str, int] | np.ndarray]) -> list[FeatureValue]:
    categories = {category for level in levels if isinstance(level, Mapping) for category in level}
    if categories:
        return list[FeatureValue](sorted(categories))
    edges = np.unique(np.concatenate([np.asarray(level) for level in levels]))
    return [float(edges[0] - 1), *((edges[:-1] + edges[1:]) / 2).tolist(), float(edges[-1] + 1)]


class PairOracle:
    """The predicted class of a fitted model on every combination of one value for each atom."""

    def __init__(self, ebm: ExplainableBoostingClassifier) -> None:
        """Read the fitted model."""
        self.names: list[str] = list(ebm.feature_names_in_)
        self.values: list[list[FeatureValue]] = [_representatives(levels) for levels in ebm.bins_]
        self.cuts: list[np.ndarray | None] = [
            None if isinstance(levels[0], dict) else np.unique(np.concatenate([np.asarray(level) for level in levels]))
            for levels in ebm.bins_
        ]
        self.shape: tuple[int, ...] = tuple(len(values) for values in self.values)
        grid = list(itertools.product(*self.values))
        columns = {name: np.array([row[position] for row in grid]) for position, name in enumerate(self.names)}
        self.predicted: np.ndarray = np.asarray(ebm.predict(frame_of_columns(columns))).reshape(self.shape)

    def atom_of(self, row: Sequence[FeatureValue]) -> tuple[int, ...]:
        """Find the atom that holds each value of the row.

        Returns
        -------
        tuple[int, ...]
            The atom of each feature.

        """
        atoms = []
        for values, cuts, value in zip(self.values, self.cuts, row, strict=True):
            if cuts is None:
                atoms.append(values.index(value))
            else:
                # a value on a cut belongs to the interval that starts at the cut
                assert isinstance(value, int | float)
                atoms.append(int(np.searchsorted(cuts, value, side="right")))
        return tuple(atoms)

    def _distances(self, atom: tuple[int, ...], accepts: Callable[[tuple[int, ...]], bool]) -> list[int]:
        """Count the features that differ from the atom, for each combination that the test accepts.

        Returns
        -------
        list[int]
            One count for each accepted combination.

        """
        return [
            sum(a != b for a, b in zip(atom, other, strict=True))
            for other in itertools.product(*(range(size) for size in self.shape))
            if accepts(other)
        ]

    def smallest_flip(self, atom: tuple[int, ...]) -> int | None:
        """Find the fewest features to change so that the predicted class changes.

        Returns
        -------
        int | None
            The number of features, or ``None`` if no combination has another class.

        """
        return min(self._distances(atom, lambda other: self.predicted[other] != self.predicted[atom]), default=None)

    def smallest_reach(self, atom: tuple[int, ...], target: object) -> int | None:
        """Find the fewest features to change so that the model predicts the target class.

        Returns
        -------
        int | None
            The number of features, or ``None`` if no combination has the target class.

        """
        return min(self._distances(atom, lambda other: self.predicted[other] == target), default=None)

    def smallest_sufficient(self, atom: tuple[int, ...]) -> int:
        """Find the fewest features that fix the predicted class whatever the other features are.

        Returns
        -------
        int
            The number of features.

        """
        feature_count = len(atom)
        for size in range(feature_count + 1):
            for fixed in itertools.combinations(range(feature_count), size):
                index = tuple(atom[f] if f in fixed else slice(None) for f in range(feature_count))
                if np.all(self.predicted[index] == self.predicted[atom]):
                    return size
        return feature_count


@pytest.fixture(scope="module")
def pair_models(
    fit_ebm: Callable[..., ExplainableBoostingClassifier],
) -> list[tuple[ExplainableBoostingClassifier, PandasFrame]]:
    models = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        frame = frame_of_matrix(rng.normal(size=(500, 3)), FEATURES)
        target = ((frame["a"] * frame["b"] > 0) ^ (frame["c"] > 0.5)).astype(int)
        ebm = fit_ebm(frame, target, interactions=2, random_state=seed, options=FEW_BINS)
        models.append((ebm, frame))
    return models


def _reason(facts: LocalFacts) -> SufficientReason:
    """Read the sufficient reason of facts that must have one.

    Returns
    -------
    SufficientReason
        The reason.

    """
    assert facts.sufficient_reason is not None
    return facts.sufficient_reason


def _facts(ebm: ExplainableBoostingClassifier, frame: PandasFrame, row: int) -> LocalFacts:
    instance: dict[str, FeatureValue] = {name: float(frame[name].iloc[row]) for name in FEATURES}
    return facts_module.compute_local_facts(ebm, instance, LocalOptions(confidence_level=0, min_support=0))


@pytest.mark.parametrize("row", INSTANCE_ROWS)
@pytest.mark.parametrize("seed", SEEDS)
def test_the_facts_match_the_oracle_of_the_atoms(
    pair_models: list[tuple[ExplainableBoostingClassifier, PandasFrame]],
    seed: int,
    row: int,
) -> None:
    ebm, frame = pair_models[seed]
    oracle = PairOracle(ebm)
    atom = oracle.atom_of([float(frame[name].iloc[row]) for name in FEATURES])
    facts = _facts(ebm, frame, row)
    smallest_flip = oracle.smallest_flip(atom)
    assert (facts.counterfactuals[0].cost if facts.counterfactuals else None) == smallest_flip
    assert len(_reason(facts).features) == oracle.smallest_sufficient(atom)
    assert _reason(facts).minimality is MinimalityStatus.SOLVER_PROOF

    # A model where each feature pushes one way, so that a decision far from the boundary needs several changes.


@pytest.fixture(scope="module")
def additive_with_pair(
    fit_ebm: Callable[..., ExplainableBoostingClassifier],
) -> tuple[ExplainableBoostingClassifier, PandasFrame]:
    rng = np.random.default_rng(7)
    frame = frame_of_matrix(rng.normal(size=(600, 3)) * 1.5, FEATURES)
    target = (frame["a"] + frame["b"] + frame["c"] + 0.8 * frame["a"] * frame["b"] > 0).astype(int)
    ebm = fit_ebm(frame, target, interactions=2, random_state=7, options=FEW_BINS)
    return ebm, frame


@pytest.mark.parametrize("corner", CORNERS)
def test_the_facts_match_the_oracle_far_from_the_boundary(
    additive_with_pair: tuple[ExplainableBoostingClassifier, PandasFrame],
    corner: tuple[float, float, float],
) -> None:
    ebm, _ = additive_with_pair
    oracle = PairOracle(ebm)
    atom = oracle.atom_of(corner)
    facts = facts_module.compute_local_facts(
        ebm,
        dict[str, FeatureValue](zip(FEATURES, corner, strict=True)),
        LocalOptions(confidence_level=0, min_support=0),
    )
    assert (facts.counterfactuals[0].cost if facts.counterfactuals else None) == oracle.smallest_flip(atom)
    assert len(_reason(facts).features) == oracle.smallest_sufficient(atom)


@pytest.fixture(scope="module")
def categorical_pair_model(
    fit_ebm: Callable[..., ExplainableBoostingClassifier],
) -> tuple[ExplainableBoostingClassifier, list[dict[str, FeatureValue]]]:
    rng = np.random.default_rng(3)
    count = 600
    group = rng.choice(["p", "q", "r"], size=count)
    frame = frame_of_columns({"a": rng.normal(size=count), "g": group, "c": rng.normal(size=count)})
    target = np.where(group == "p", frame["a"] > 0, np.where(group == "q", frame["a"] < 0, frame["c"] > 0.3))
    ebm = fit_ebm(frame, target.astype(int), interactions=2, random_state=3, options=FEW_BINS)
    rows: list[dict[str, FeatureValue]] = [
        {"a": float(a), "g": str(g), "c": float(c)} for a, g, c in zip(frame["a"], frame["g"], frame["c"], strict=False)
    ]
    return ebm, rows


@pytest.mark.parametrize("row", range(12))
def test_the_facts_of_a_model_with_a_category_in_a_pair_term_match_the_oracle(
    categorical_pair_model: tuple[ExplainableBoostingClassifier, list[dict[str, FeatureValue]]],
    row: int,
) -> None:
    ebm, rows = categorical_pair_model
    oracle = PairOracle(ebm)
    instance = rows[row]
    atom = oracle.atom_of(list(instance.values()))
    facts = facts_module.compute_local_facts(ebm, instance, LocalOptions(confidence_level=0, min_support=0))
    assert (facts.counterfactuals[0].cost if facts.counterfactuals else None) == oracle.smallest_flip(atom)
    assert len(_reason(facts).features) == oracle.smallest_sufficient(atom)


@pytest.fixture(scope="module")
def multiclass_pair_model(
    fit_ebm: Callable[..., ExplainableBoostingClassifier],
) -> tuple[ExplainableBoostingClassifier, PandasFrame]:
    rng = np.random.default_rng(5)
    frame = frame_of_matrix(rng.normal(size=(600, 3)), FEATURES)
    target = np.digitize(frame["a"] + 0.7 * frame["b"] * frame["c"] + 0.3 * frame["c"], [-0.5, 0.5])
    return fit_ebm(frame, target, interactions=2, random_state=5, options=FEW_BINS), frame


@pytest.mark.parametrize("corner", CORNERS[::2])
def test_the_facts_of_a_multiclass_model_match_the_oracle_for_a_flip_and_for_a_target_class(
    multiclass_pair_model: tuple[ExplainableBoostingClassifier, PandasFrame],
    corner: tuple[float, float, float],
) -> None:
    ebm, _ = multiclass_pair_model
    oracle = PairOracle(ebm)
    atom = oracle.atom_of(corner)
    instance = dict[str, FeatureValue](zip(FEATURES, corner, strict=True))
    facts = facts_module.compute_local_facts(ebm, instance, LocalOptions(confidence_level=0, min_support=0))
    assert (facts.counterfactuals[0].cost if facts.counterfactuals else None) == oracle.smallest_flip(atom)
    assert len(_reason(facts).features) == oracle.smallest_sufficient(atom)
    others = [int(label) for label in ebm.classes_ if label != oracle.predicted[atom]]
    for label in others:
        reached = facts_module.compute_local_facts(
            ebm,
            instance,
            LocalOptions(confidence_level=0, min_support=0, target_class=label),
        )
        assert (reached.counterfactuals[0].cost if reached.counterfactuals else None) == oracle.smallest_reach(
            atom,
            label,
        )
