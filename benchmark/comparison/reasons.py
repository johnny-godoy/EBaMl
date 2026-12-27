"""The comparison of the features behind a prediction: a sufficient reason against Anchors, SHAP and LIME.

An answer is a set of features. The suite asks one question of every set: if these features keep their values, can the
other features still change the class? An additive model gives the exact answer, because the worst case of a sum is the
sum of the worst cases. ``Bounds`` computes it from the term scores of ``interpret``, and not with ``ebaml``.

A ranking has no size of its own, so the suite takes the shortest prefix of the ranking that keeps the class, and the
prefix as long as the sufficient reason. It also computes the faithfulness of TalkToModel (Slack et al., 2023) for each
ranking.
"""

import itertools
import warnings
from collections.abc import Sequence

import attrs
import numpy as np

from benchmark.comparison.datasets import load
from benchmark.comparison.jobs import attempt, check_refusals, run_jobs, write_results
from benchmark.comparison.models import fit_job, fit_jobs, fitted
from benchmark.comparison.reason_methods import RANKING_METHODS, SET_METHODS, Explainer, Question, codes_of
from benchmark.comparison.reason_scores import Bounds, Extremes, PersonScore, Row, Scorer, summarize
from benchmark.comparison.tables import SEED, split

DATASETS = ("german", "adult", "taiwan", "heloc", "compas", "diabetes")
PEOPLE = 100


def _order(weights: Sequence[float]) -> list[int]:
    order: list[int] = np.argsort(-np.abs(np.asarray(weights)), kind="stable").tolist()
    return order


@attrs.frozen
class _Asked:
    """One method with two seeds, and the sufficient reason that sets the size of the prefixes."""

    scorer: Scorer
    explain: Explainer
    explain_again: Explainer
    reference: Explainer
    ranks: bool

    def ask(self, person: int, row: Row) -> PersonScore:
        """Ask the method about a person, and score the answer.

        Parameters
        ----------
        person: int
            The position of the person.
        row: Row
            The person.

        Returns
        -------
        PersonScore
            The score. An exception of the method is a failure with its name.

        """
        first, second = attempt(lambda: self.explain(row)), attempt(lambda: self.explain_again(row))
        answer, again, seconds = first.result, second.result, first.seconds
        if answer is None or again is None:
            error = first.error or second.error
            return PersonScore(person, None, None, None, stable=False, seconds=seconds, error=error)
        if not self.ranks:
            fixed = [int(position) for position in answer]
            return PersonScore(person, self.scorer.score(row, fixed), None, None, set(answer) == set(again), seconds)
        order, size = _order(answer), len(self.reference(row))
        return PersonScore(
            person,
            self.scorer.score(row, self.scorer.shortest_prefix(row, order)),
            self.scorer.score(row, order[:size]),
            self.scorer.faithfulness(row, order),
            set(order[:size]) == set(_order(again)[:size]),
            seconds,
        )


def run_job(job: tuple[str, str, int]) -> list[PersonScore]:
    """Run one method on the people of one dataset.

    Parameters
    ----------
    job: tuple[str, str, int]
        The dataset, the method and the most people.

    Returns
    -------
    list[PersonScore]
        One score for each person.

    """
    warnings.filterwarnings("ignore")
    name, key, people = job
    data = split(load(name))
    model = fitted(name, data)
    questions = [Question(model, data.training, codes_of(data.training), seed) for seed in (SEED, SEED + 1)]
    make = {**SET_METHODS, **RANKING_METHODS}[key]
    asked = _Asked(
        Scorer(model, data.training, Bounds.of(model), Extremes.of(model, data.training)),
        explain=make(questions[0]),
        explain_again=make(questions[1]),
        reference=SET_METHODS["ebaml"](questions[0]),
        ranks=key in RANKING_METHODS,
    )
    return list(itertools.starmap(asked.ask, enumerate(data.test.rows[:people])))


# the probability above which the model gives the good outcome
THRESHOLD = 0.5


@attrs.frozen
class Example:
    """Two people of the data who agree on the rule of Anchors, and whom the model puts in different classes.

    Attributes
    ----------
    names: list[str]
        The features.
    person: list[str]
        The values of the person whom Anchors explains.
    other: list[str]
        The values of the person of the training rows.
    rule: list[str]
        The features of the rule.
    reason: list[str]
        The features of the sufficient reason.
    probabilities: list[float]
        The probability of the good outcome for the person and for the other person.
    agreeing: int
        The training rows that agree with the person on the rule.
    refuting: int
        Those of them that get the other class.

    """

    names: list[str]
    person: list[str]
    other: list[str]
    rule: list[str]
    reason: list[str]
    probabilities: list[float]
    agreeing: int
    refuting: int


def find_example(name: str = "adult") -> Example:
    """Find the first person whose rule a real person of the training rows refutes.

    Parameters
    ----------
    name: str
        The dataset.

    Returns
    -------
    Example
        The two people. If several people refute the rule, the one with the most certain prediction.

    Raises
    ------
    LookupError
        If no real person refutes a rule.

    """
    data = split(load(name))
    model, names = fitted(name, data), data.training.names
    question = Question(model, data.training, codes_of(data.training), SEED)
    anchors, reference = SET_METHODS["anchors"](question), SET_METHODS["ebaml"](question)
    good = model.predict_proba(data.training.rows)[:, 1]
    for row in data.test.rows:
        rule = [int(position) for position in anchors(row)]
        agreeing = np.all(data.training.rows[:, rule] == row[rule], axis=1)
        own = float(model.predict_proba(row.reshape(1, -1))[0, 1])
        refuting = np.flatnonzero(agreeing & ((good > THRESHOLD) != (own > THRESHOLD)))
        if refuting.size:
            other = int(refuting[np.abs(good[refuting] - own).argmax()])
            return Example(
                names,
                [str(value) for value in row],
                [str(value) for value in data.training.rows[other]],
                [names[position] for position in rule],
                [names[int(position)] for position in reference(row)],
                [own, float(good[other])],
                int(agreeing.sum()),
                int(refuting.size),
            )
    msg = f"No training row of {name} refutes a rule."
    raise LookupError(msg)


def run(*, people: int = PEOPLE, workers: int = 4, progress: bool = True) -> None:
    """Run the suite, and write its results.

    Parameters
    ----------
    people: int
        The most people of each dataset.
    workers: int
        The number of processes.
    progress: bool
        Whether to show a progress bar.

    """
    run_jobs(fit_job, fit_jobs(DATASETS), workers=workers, progress=progress)
    pairs = list(itertools.product(DATASETS, [*SET_METHODS, *RANKING_METHODS]))
    answers = run_jobs(run_job, [(*pair, people) for pair in pairs], workers=workers, progress=progress)
    for (name, method), scores in zip(pairs, answers, strict=True):
        check_refusals(f"{method} on {name}", [score.error for score in scores])
    widths = {name: len(load(name).names) for name in DATASETS}
    summaries = [
        summarize(name, method, widths[name], scores) for (name, method), scores in zip(pairs, answers, strict=True)
    ]
    write_results("reasons", summaries, raw=answers)
    write_results("reason_example", find_example())
