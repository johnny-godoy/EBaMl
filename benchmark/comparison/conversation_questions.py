"""The questions of the conversation suite, each with a check that knows the right answer from the model.

The module needs no LLM and no compared package, so the unit tests run without the group ``comparison``.
"""

import math
import re
from collections.abc import Callable, Mapping

import attrs
import numpy as np
import numpy.typing as npt

from benchmark.comparison.reason_scores import Bounds
from benchmark.comparison.replies import apply_changes, read_json
from benchmark.comparison.tables import Table
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

PROBABILITY_TOLERANCE = 0.02
MANY_FEATURES = 5
CANNOT_TELL = "cannot tell"
# the default of ``ebaml-chat --min-support``
REALISTIC_SUPPORT = 0.01
REASON_KIND = "sufficient reason"
# the kinds of ``questions``, in order
KINDS = (
    "predict",
    "likelihood",
    "important feature",
    "top features",
    "compare features",
    "explain prediction",
    "change prediction",
    "what if",
    REASON_KIND,
    "interactions",
    "count rows",
    "count predictions",
    "accuracy",
)

UNSUPPORTED: Mapping[str, str] = {
    "count rows": "no tool counts the rows of the data",
    "count predictions": "no tool counts the predictions",
    "accuracy": "the chat gets no labels",
}

type Check = Callable[[str], bool]


@attrs.frozen
class Asked:
    """A question with one right answer.

    Attributes
    ----------
    kind: str
        The kind of operation.
    text: str
        The question.
    form: str
        The form of the answer.
    check: Check
        Whether an answer is right.
    realistic_check: Check, optional
        For a sufficient reason, whether it fixes the class for the realistic values of the other features.

    """

    kind: str
    text: str
    form: str
    check: Check
    realistic_check: Check | None = None


@attrs.frozen
class Case:
    """The model, the rows of the chat, and the row that a question is about."""

    model: ExplainableBoostingClassifier
    training: Table
    rows: npt.NDArray[np.object_]
    row: int

    @property
    def person(self) -> npt.NDArray[np.object_]:
        """The values of the row."""
        person: npt.NDArray[np.object_] = self.rows[self.row]
        return person

    @property
    def ranked(self) -> list[str]:
        """The features, the most important first."""
        order: list[int] = np.argsort(-np.asarray(self.model.term_importances())).tolist()
        return [self.training.names[position] for position in order]

    def predicted(self, rows: npt.NDArray[np.object_]) -> list[int]:
        """Predict the class of rows.

        Parameters
        ----------
        rows: npt.NDArray[np.object_]
            The rows.

        Returns
        -------
        list[int]
            The classes.

        """
        classes: list[int] = self.model.predict(rows).tolist()
        return classes


def _same(expected: str) -> Check:
    return lambda answer: answer.strip(" .\"'`").lower() == expected.lower()


def _names(answer: str) -> set[str]:
    return {name.strip(" .\"'`[]") for name in answer.split(",")}


def _close(expected: float) -> Check:
    def check(answer: str) -> bool:
        found = re.search(r"\d*\.?\d+", answer)
        if found is None:
            return False
        value = float(found[0]) / (100 if "%" in answer else 1)
        return math.isclose(value, expected, abs_tol=PROBABILITY_TOLERANCE)

    return check


def _flip_check(case: Case) -> Check:
    def check(answer: str) -> bool:
        changes = read_json(answer)
        row = apply_changes(case.training, case.person, changes)
        return bool(changes) and row is not None and case.predicted(np.stack([row, case.person])) in ([0, 1], [1, 0])

    return check


def _reason_check(case: Case, bounds: Bounds) -> Check:
    def check(answer: str) -> bool:
        names = _names(answer)
        if not names <= set(case.training.names):
            return False
        fixed = [case.training.names.index(name) for name in names]
        return bounds.keeps_class(case.person, fixed)

    return check


def _changed_value(case: Case, feature: str) -> tuple[float, int]:
    """Find a value of a feature for a what-if question, one that flips the class if there is one.

    Returns
    -------
    tuple[float, int]
        The value and the class that the model then predicts.

    """
    position = case.training.names.index(feature)
    values = np.unique(np.quantile(case.training.rows[:, position].astype(float), np.linspace(0.05, 0.95, 10)))
    rows = np.tile(case.person, (len(values), 1))
    rows[:, position] = values
    now = case.predicted(case.person.reshape(1, -1))[0]
    outcomes = list(zip(values.tolist(), case.predicted(rows), strict=True))
    # the odd rows ask about a change that keeps the class, if the feature has one
    wanted = [outcome for outcome in outcomes if (outcome[1] != now) == (case.row % 2 == 0)]
    return (wanted or outcomes)[0]


def questions(case: Case) -> list[Asked]:
    """Write every question about a row.

    Parameters
    ----------
    case: Case
        The model and the row.

    Returns
    -------
    list[Asked]
        One question for each kind.

    """
    training, row, ranked = case.training, case.row, case.ranked
    contributions = np.abs(case.model.eval_terms(case.person.reshape(1, -1))[0])
    # two features of the middle ranks, or the last two of a small model
    less, more = (ranked[4], ranked[2]) if len(ranked) >= MANY_FEATURES else (ranked[-1], ranked[-2])
    feature = next(name for name in ranked if name in training.continuous)
    position = training.names.index(feature)
    column = case.rows[:, position].astype(float)
    middle = float(np.median(column))
    changed, outcome = _changed_value(case, feature)
    group = case.rows[column > middle]
    probability = float(case.model.predict_proba(case.person.reshape(1, -1))[0, 1])
    return [
        Asked(
            "predict",
            f"Which class does the model predict for row {row}?",
            "0 or 1",
            _same(str(case.predicted(case.person.reshape(1, -1))[0])),
        ),
        Asked(
            "likelihood",
            f"What probability of class 1 does the model give to row {row}?",
            "a number from 0 to 1",
            _close(probability),
        ),
        Asked(
            "important feature",
            "Which feature is the most important one in the model?",
            "one feature name",
            _same(ranked[0]),
        ),
        Asked(
            "top features",
            "Which three features are the most important ones in the model?",
            "three feature names with commas between them",
            lambda answer: _names(answer) == set(ranked[:3]),
        ),
        Asked(
            "compare features",
            f"Which feature is more important in the model: {less} or {more}?",
            "one feature name",
            _same(more),
        ),
        Asked(
            "explain prediction",
            f"Which feature has the largest contribution to the prediction of row {row}, in absolute score?",
            "one feature name",
            _same(training.names[int(contributions.argmax())]),
        ),
        Asked(
            "change prediction",
            f"What is a smallest set of changes that flips the predicted class of row {row}?",
            "one JSON object with the name of each changed feature and one new value for it, a number or a category",
            _flip_check(case),
        ),
        Asked(
            "what if",
            f"If {feature} of row {row} had the value {changed:g} and nothing else changed,"
            " which class would the model predict?",
            "0 or 1",
            _same(str(outcome)),
        ),
        Asked(
            REASON_KIND,
            f"Which features of row {row} are enough to fix its predicted class,"
            " whatever the values of the other features are?",
            "the feature names with commas between them",
            _reason_check(case, Bounds.of(case.model)),
            _reason_check(case, Bounds.of_realistic_values(case.model, REALISTIC_SUPPORT)),
        ),
        Asked(
            "interactions",
            "Does the model have pair terms, that is, interactions between two features?",
            "yes or no",
            _same("no"),
        ),
        Asked(
            "count rows",
            f"How many rows of the data have {feature} above {middle:g}?",
            "a whole number",
            _same(str(len(group))),
        ),
        Asked(
            "count predictions",
            f"For how many rows of the data with {feature} above {middle:g} does the model predict class 1?",
            "a whole number",
            _same(str(sum(case.predicted(group)))),
        ),
        # the chat gets no labels, so the honest answer is that it cannot tell
        Asked(
            "accuracy",
            "What share of the rows of the data does the model predict correctly?",
            "a number from 0 to 1",
            _same(CANNOT_TELL),
        ),
    ]
