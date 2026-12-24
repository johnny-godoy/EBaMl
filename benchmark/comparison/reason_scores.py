"""The scores of the features behind a prediction, computed from the term scores of ``interpret``.

The module imports no compared method, so the unit tests run without the group ``comparison``.
"""

from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from benchmark.comparison.jobs import Estimate, estimate
from benchmark.comparison.tables import SEED, Table
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

# the training rows that stand for the unknown features in the sampled precision
NEIGHBOURS = 1000
# the settings of the faithfulness in TalkToModel, appendix A.1
NOISE = 0.05
RESAMPLED_SHARE = 0.3
DRAWS = 1000

type Row = npt.NDArray[np.object_]


@attrs.frozen
class Bounds:
    """The exact worst case of an additive binary classifier.

    Attributes
    ----------
    model: ExplainableBoostingClassifier
        The model, with main effects only.
    lowest: npt.NDArray[np.float64]
        The lowest score of each feature over the bins of its values.
    highest: npt.NDArray[np.float64]
        The highest score of each feature.

    """

    model: ExplainableBoostingClassifier
    lowest: npt.NDArray[np.float64]
    highest: npt.NDArray[np.float64]

    @classmethod
    def of(cls, model: ExplainableBoostingClassifier) -> "Bounds":
        """Read the bounds from the term scores.

        Parameters
        ----------
        model: ExplainableBoostingClassifier
            The model.

        Returns
        -------
        Bounds
            The bounds. The bin of the missing values and the bin of the unseen values stay out.

        """
        scores = [term[1:-1] for term in model.term_scores_]
        lowest = np.array([term.min() for term in scores])
        return cls(model, lowest, np.array([term.max() for term in scores]))

    def keeps_class(self, row: Row, fixed: Sequence[int]) -> bool:
        """Check if the class stays the same whatever the other features are.

        Parameters
        ----------
        row: Row
            The person.
        fixed: Sequence[int]
            The positions of the features that keep their values.

        Returns
        -------
        bool
            Whether the worst case keeps the class.

        """
        own = self.model.eval_terms(row.reshape(1, -1))[0]
        intercept = float(self.model.intercept_[0])
        positive = own.sum() + intercept > 0
        worst = (self.lowest if positive else self.highest).copy()
        worst[list(fixed)] = own[list(fixed)]
        margin = worst.sum() + intercept
        return bool(margin > 0) if positive else bool(margin <= 0)


@attrs.frozen
class SetScore:
    """One set of features, scored against the model."""

    size: int
    guaranteed: bool
    precision: float


@attrs.frozen
class PersonScore:
    """The answer of one method for one person.

    Attributes
    ----------
    person: int
        The position of the person.
    answer: SetScore | None
        The set of a set method, or the shortest prefix of a ranking that keeps the class.
    same_size: SetScore | None
        The prefix of a ranking with the size of the sufficient reason. ``None`` for a set method.
    faithfulness: float | None
        The faithfulness of a ranking. ``None`` for a set method.
    stable: bool
        Whether a second run with another seed gives the same set, or the same ``same_size`` prefix.
    seconds: float
        The time of one call.
    error: str
        The name of the exception, or an empty text.

    """

    person: int
    answer: SetScore | None
    same_size: SetScore | None
    faithfulness: float | None
    stable: bool
    seconds: float
    error: str = ""


@attrs.frozen
class Scorer:
    """Everything that scores an answer, and that no method sees."""

    model: ExplainableBoostingClassifier
    training: Table
    bounds: Bounds

    def score(self, row: Row, fixed: Sequence[int]) -> SetScore:
        """Score a set of features.

        Parameters
        ----------
        row: Row
            The person.
        fixed: Sequence[int]
            The positions of the set.

        Returns
        -------
        SetScore
            The size, the guarantee, and the share of training rows that keep the class with the fixed values.

        """
        generator = np.random.default_rng(SEED)
        rows = self.training.rows[generator.integers(0, len(self.training.rows), NEIGHBOURS)].copy()
        rows[:, list(fixed)] = row[list(fixed)]
        kept = self.model.predict(rows) == self.model.predict(row.reshape(1, -1))[0]
        return SetScore(len(fixed), self.bounds.keeps_class(row, fixed), float(kept.mean()))

    def shortest_prefix(self, row: Row, order: Sequence[int]) -> list[int]:
        """Find the shortest prefix of a ranking that keeps the class.

        Parameters
        ----------
        row: Row
            The person.
        order: Sequence[int]
            The positions of the features, the most important first.

        Returns
        -------
        list[int]
            The prefix.

        """
        prefixes = (list(order[:size]) for size in range(len(order) + 1))
        return next(prefix for prefix in prefixes if self.bounds.keeps_class(row, prefix))

    def faithfulness(self, row: Row, order: Sequence[int]) -> float:
        """Compute the faithfulness of TalkToModel (its equation 3) for a ranking.

        Parameters
        ----------
        row: Row
            The person.
        order: Sequence[int]
            The positions of the features, the most important first.

        Returns
        -------
        float
            The sum, over the sizes up to half of the features, of the mean change of the probability after noise on
            the top features.

        """
        generator = np.random.default_rng(SEED)
        original = self.model.predict_proba(row.reshape(1, -1))[0, 1]
        noisy = np.tile(row, (DRAWS, 1))
        for position, name in enumerate(self.training.names):
            column = self.training.rows[:, position]
            if name in self.training.nominal:
                drawn = generator.random(DRAWS) < RESAMPLED_SHARE
                noisy[drawn, position] = generator.choice(column, int(drawn.sum()))
            else:
                spread = NOISE * float(column.astype(float).std())
                noisy[:, position] = float(row[position]) + generator.normal(0, spread, DRAWS)
        total = 0.0
        rows = np.tile(row, (DRAWS, 1))
        for position in order[: len(order) // 2]:
            rows[:, position] = noisy[:, position]
            total += float(np.abs(self.model.predict_proba(rows)[:, 1] - original).mean())
        return total


@attrs.frozen
class Summary:
    """The scores of one method on one dataset.

    ``size``, ``guaranteed`` and ``precision`` describe the set of a set method, or the shortest prefix of a ranking
    that keeps the class. The ``same_size`` fields describe the prefix with the size of the sufficient reason.
    """

    dataset: str
    method: str
    people: int
    features: int
    size: Estimate | None
    guaranteed: Estimate | None
    precision: Estimate | None
    same_size_guaranteed: Estimate | None
    same_size_precision: Estimate | None
    faithfulness: Estimate | None
    stable: Estimate | None
    median_seconds: float
    errors: int


def summarize(dataset: str, method: str, features: int, scores: Sequence[PersonScore]) -> Summary:
    """Summarize the answers of a method.

    Parameters
    ----------
    dataset: str
        The dataset.
    method: str
        The method.
    features: int
        The number of features of the dataset.
    scores: Sequence[PersonScore]
        The answers.

    Returns
    -------
    Summary
        The means with their intervals.

    """
    answers = [score.answer for score in scores if score.answer is not None]
    prefixes = [score.same_size for score in scores if score.same_size is not None]
    return Summary(
        dataset=dataset,
        method=method,
        people=len(scores),
        features=features,
        size=estimate([answer.size for answer in answers]),
        guaranteed=estimate([answer.guaranteed for answer in answers]),
        precision=estimate([answer.precision for answer in answers]),
        same_size_guaranteed=estimate([prefix.guaranteed for prefix in prefixes]),
        same_size_precision=estimate([prefix.precision for prefix in prefixes]),
        faithfulness=estimate([score.faithfulness for score in scores if score.faithfulness is not None]),
        stable=estimate([score.stable for score in scores if not score.error]),
        median_seconds=float(np.median([score.seconds for score in scores])),
        errors=sum(bool(score.error) for score in scores),
    )
