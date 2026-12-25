"""The methods that name the features behind one prediction: EBaMl, Anchors, and the rankings of SHAP and LIME.

EBaMl and Anchors return a set of features. InterpretML, SHAP and LIME return a number for each feature, so their
answer is a ranking. ``reasons.py`` scores both forms against the model.
"""

import types
import typing
from collections.abc import Callable, Mapping
from typing import Protocol

import attrs
import lime.lime_tabular
import numpy as np
import numpy.typing as npt
import shap
from anchor.anchor_tabular import AnchorTabularExplainer

from benchmark.comparison.tables import Table
from ebaml import LocalOptions, compute_local_facts
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

# the default of the Anchors paper: the prediction stays the same for 95 % of the neighbours
ANCHOR_PRECISION = 0.95
BACKGROUND_ROWS = 100


class NoReasonError(RuntimeError):
    """The method gives no reason, because the prediction is not certain at the asked confidence."""


type Numbers = npt.NDArray[np.float64]


@attrs.frozen
class Codes:
    """The numbers that stand for the categories, because Anchors, SHAP and LIME take a matrix of numbers.

    Attributes
    ----------
    names: list[str]
        The features.
    categories: dict[int, list[str]]
        The categories of each nominal column, by the position of the column.

    """

    names: list[str]
    categories: dict[int, list[str]]

    def encode(self, rows: npt.NDArray[np.object_]) -> Numbers:
        """Replace each category with its position.

        Parameters
        ----------
        rows: npt.NDArray[np.object_]
            The rows.

        Returns
        -------
        Numbers
            The matrix.

        """
        columns = [
            np.searchsorted(self.categories[position], column.astype(str))
            if position in self.categories
            else column.astype(float)
            for position, column in enumerate(rows.T)
        ]
        return np.column_stack(columns).astype(float)

    def decode(self, numbers: Numbers) -> npt.NDArray[np.object_]:
        """Replace each position with its category.

        Parameters
        ----------
        numbers: Numbers
            The matrix.

        Returns
        -------
        npt.NDArray[np.object_]
            The rows.

        """
        rows = np.asarray(numbers, dtype=float).astype(object)
        for position, categories in self.categories.items():
            rows[:, position] = np.asarray(categories, dtype=object)[numbers[:, position].astype(int)]
        return rows


def codes_of(table: Table) -> Codes:
    """List the categories of a table.

    Parameters
    ----------
    table: Table
        The training rows.

    Returns
    -------
    Codes
        The codes.

    """
    positions = [table.names.index(name) for name in table.nominal]
    return Codes(
        table.names,
        {position: np.unique(table.rows[:, position].astype(str)).tolist() for position in positions},
    )


@attrs.frozen
class Question:
    """What every method gets.

    Attributes
    ----------
    model: ExplainableBoostingClassifier
        The model to explain.
    training: Table
        The training rows.
    codes: Codes
        The codes of the categories.
    seed: int
        The seed of the sampling. A second run with another seed measures the stability.

    """

    model: ExplainableBoostingClassifier
    training: Table
    codes: Codes
    seed: int

    def probability(self, numbers: Numbers) -> Numbers:
        """Predict the probability of each class from encoded rows.

        Parameters
        ----------
        numbers: Numbers
            The encoded rows.

        Returns
        -------
        Numbers
            One column for each class.

        """
        return typing.cast("Numbers", self.model.predict_proba(self.codes.decode(numbers)))


class Explainer(Protocol):
    """A fitted method: a set of positions for a set method, or a weight for each feature for a ranking method."""

    def __call__(self, row: npt.NDArray[np.object_], /) -> list[float]:
        """Explain the prediction of a row."""
        ...


def _reason(question: Question, options: LocalOptions, *, fitted: bool = False) -> Explainer:
    names = question.training.names

    def explain(row: npt.NDArray[np.object_]) -> list[float]:
        facts = compute_local_facts(question.model, dict(zip(names, row, strict=True)), options)
        reason = facts.sufficient_reason
        if reason is None and fitted:
            reason = facts.fitted_sufficient_reason
        if reason is None:
            raise NoReasonError
        return [float(names.index(name)) for name in reason.features]

    return explain


def _ebaml(question: Question) -> Explainer:
    options = LocalOptions(confidence_level=0.0, min_support=0.0, max_steps=1, n_samples=1, seed=question.seed)
    return _reason(question, options)


def _ebaml_supported(question: Question) -> Explainer:
    return _reason(question, LocalOptions(max_steps=1, n_samples=1, seed=question.seed))


def _ebaml_fitted(question: Question) -> Explainer:
    return _reason(question, LocalOptions(max_steps=1, n_samples=1, seed=question.seed), fitted=True)


def _anchors(question: Question) -> Explainer:
    explainer = AnchorTabularExplainer(
        [0, 1],
        question.training.names,
        question.codes.encode(question.training.rows),
        question.codes.categories,
    )

    def explain(row: npt.NDArray[np.object_]) -> list[float]:
        # Anchors draws from the global generator of numpy
        np.random.seed(question.seed)  # ruff: ignore[numpy-legacy-random] -- Anchors reads the global generator only
        found = explainer.explain_instance(
            question.codes.encode(row.reshape(1, -1))[0],
            lambda numbers: question.probability(np.asarray(numbers, dtype=float)).argmax(axis=1),
            threshold=ANCHOR_PRECISION,
        )
        return [float(position) for position in sorted(set(found.features()))]

    return explain


def _interpretml(question: Question) -> Explainer:
    def explain(row: npt.NDArray[np.object_]) -> list[float]:
        weights: list[float] = question.model.eval_terms(row.reshape(1, -1))[0].tolist()
        return weights

    return explain


def _shap(question: Question) -> Explainer:
    generator = np.random.default_rng(question.seed)
    encoded = question.codes.encode(question.training.rows)
    background = encoded[generator.choice(len(encoded), BACKGROUND_ROWS, replace=False)]
    explainer = shap.KernelExplainer(lambda numbers: question.probability(numbers)[:, 1], background)

    def explain(row: npt.NDArray[np.object_]) -> list[float]:
        # KernelSHAP draws the coalitions from the global generator of numpy
        np.random.seed(question.seed)  # ruff: ignore[numpy-legacy-random] -- KernelSHAP reads the global generator only
        values = explainer.shap_values(question.codes.encode(row.reshape(1, -1)), silent=True)
        return np.asarray(values)[0].tolist()

    return explain


def _lime(question: Question) -> Explainer:
    explainer = lime.lime_tabular.LimeTabularExplainer(
        question.codes.encode(question.training.rows),
        feature_names=question.training.names,
        categorical_features=list(question.codes.categories),
        categorical_names=question.codes.categories,
        random_state=question.seed,
    )

    def explain(row: npt.NDArray[np.object_]) -> list[float]:
        found = explainer.explain_instance(
            question.codes.encode(row.reshape(1, -1))[0],
            question.probability,
            num_features=len(row),
        )
        weights = dict(found.as_map()[1])
        return [float(weights.get(position, 0.0)) for position, _ in enumerate(row)]

    return explain


# the methods that return a set of features
SET_METHODS: Mapping[str, Callable[[Question], Explainer]] = types.MappingProxyType({
    "ebaml": _ebaml,
    "ebaml-supported": _ebaml_supported,
    "ebaml-fitted": _ebaml_fitted,
    "anchors": _anchors,
})
# the methods that return a weight for each feature
RANKING_METHODS: Mapping[str, Callable[[Question], Explainer]] = types.MappingProxyType({
    "interpretml": _interpretml,
    "shap": _shap,
    "lime": _lime,
})
