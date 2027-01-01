"""The cases of the experiment on computed facts: six conditions in which an LLM alone is expected to fail.

Each group has its own dataset, so no person is in two groups and the cases are independent. Each rule that keeps a
case out reads the case and the model only, never an answer. The model checks each answer, not an LLM.
"""

import itertools
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

import attrs
import numpy as np
import numpy.typing as npt

from benchmark.comparison.cases import Part, case_key, choose
from benchmark.comparison.datasets import load, read_task
from benchmark.comparison.models import fitted
from benchmark.comparison.reason_scores import Bounds
from benchmark.comparison.replies import JSON, Row, apply_changes, plain_name
from benchmark.comparison.tables import SEED, Table, split
from ebaml import (
    EBMGraph,
    LocalFacts,
    LocalOptions,
    PairGraph,
    RecourseOptions,
    check_token_budget,
    compute_local_facts,
)
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

PAIR_TERMS = 5
WINES = "reg_num/wine_quality"
FIT_ROWS = 4000
# a wine is bad up to 5, medium at 6, and good from 7
QUALITY_CUTS = (6, 7)
CLASSES = ("bad", "medium", "good")
NEAR_ZERO = 0.1
# the facts of the model itself, with no confidence margin and for every value, because the LLM alone gets the same task
OPTIONS = LocalOptions(confidence_level=0.0, min_support=0.0, max_steps=3)


def _bin_of(bins: Sequence[str | tuple[float, float]], value: float | str) -> int:
    # a bin of numbers is [low, high), and the first one starts below each value that the model saw
    starts = [item[0] for item in bins if not isinstance(item, str)]
    if not starts:
        return [str(item) for item in bins].index(str(value))
    return max(int(np.searchsorted(starts, float(value), side="right")) - 1, 0)


def _text_of(model: ExplainableBoostingClassifier, term: int, rendered: list[EBMGraph | PairGraph]) -> str:
    if len(model.term_features_[term]) > 1:
        return PairGraph.from_ebm(model, model.term_names_[term]).to_text(
            check_budget=check_token_budget,
            on_render=rendered.append,
        )
    return EBMGraph.from_ebm(model, term).to_text(
        include_description=False,
        confidence_bounds=False,
        check_budget=check_token_budget,
        on_render=rendered.append,
    )


@attrs.frozen
class Problem:
    """A model, its graphs as text, and the class that a person wants.

    Attributes
    ----------
    dataset: str
        The dataset.
    model: ExplainableBoostingClassifier
        The model.
    training: Table
        The training rows, which know the categories.
    goal: str | None
        The class that the changes must reach, or ``None`` for the other class of a binary classifier.
    text: str
        The intercept and every graph, as the LLM reads them.
    graphs: list[EBMGraph | PairGraph]
        The same graphs after the simplification that makes each text fit its token budget.

    """

    dataset: str
    model: ExplainableBoostingClassifier
    training: Table
    goal: str | None
    text: str
    graphs: list[EBMGraph | PairGraph]

    @classmethod
    def of(
        cls,
        dataset: str,
        model: ExplainableBoostingClassifier,
        training: Table,
        goal: str | None = None,
    ) -> "Problem":
        """Write the graphs of a model.

        Parameters
        ----------
        dataset: str
            The dataset.
        model: ExplainableBoostingClassifier
            The model.
        training: Table
            The training rows.
        goal: str | None
            The wanted class of a model with several classes.

        Returns
        -------
        Problem
            The problem.

        """
        graphs: list[EBMGraph | PairGraph] = []
        texts = [_text_of(model, term, graphs) for term, _ in enumerate(model.term_names_)]
        intercepts = ", ".join(f"{value:.4f}" for value in np.atleast_1d(model.intercept_).tolist())
        if goal is None:
            rule = f"It predicts class {model.classes_[1]} if the sum is above 0, and class {model.classes_[0]} if not."
        else:
            names = ", ".join(str(name) for name in model.classes_)
            rule = (
                f"It has one sum for each class, in the order {names}, and it predicts the class with the largest sum."
            )
        head = (
            "The model adds the intercept, one score for each feature and, if it has graphs of two features, one score"
            f" for each such pair. {rule} Each graph gives the score for each range of values, [low, high), or for each"
            f" category.\n\nIntercept: {intercepts}"
        )
        return cls(dataset, model, training, goal, "\n\n".join([head, *texts]), graphs)

    def class_in_text(self, row: Row) -> str:
        """Compute the class that a perfect reader of the text finds.

        Parameters
        ----------
        row: Row
            The person.

        Returns
        -------
        str
            The class. It can differ from the class of the model, because a long graph is simplified.

        """
        values = dict(zip(self.training.names, row, strict=True))
        total = np.array(self.model.intercept_, dtype=np.float64)
        for graph in self.graphs:
            if isinstance(graph, PairGraph):
                axes = (graph.row, graph.column)
                cell = tuple(_bin_of(axis.x_vals, values[axis.feature_name]) for axis in axes)
                total += graph.scores[cell]
            else:
                total += graph.scores[_bin_of(graph.x_vals, values[graph.feature_name])]
        winner = int(total.argmax()) if self.goal is not None else int(total[0] > 0)
        return str(self.model.classes_[winner])

    def predict(self, row: Row) -> str:
        """Predict the class of one row.

        Parameters
        ----------
        row: Row
            The row.

        Returns
        -------
        str
            The class.

        """
        return str(self.model.predict(row.reshape(1, -1))[0])

    def options(self, locked: Collection[str] = ()) -> LocalOptions:
        """Set the options of the facts.

        Parameters
        ----------
        locked: Collection[str]
            The features that the person cannot change.

        Returns
        -------
        LocalOptions
            The options.

        """
        return attrs.evolve(OPTIONS, target_class=self.goal, recourse=RecourseOptions(immutable=locked))

    def facts(self, row: Row, locked: Collection[str] = ()) -> LocalFacts:
        """Compute the exact facts of a person.

        Parameters
        ----------
        row: Row
            The person.
        locked: Collection[str]
            The features that the person cannot change.

        Returns
        -------
        LocalFacts
            The facts.

        """
        return compute_local_facts(self.model, self.instance(row), self.options(locked))

    def instance(self, row: Row) -> dict[str, float | str]:
        """Name the values of a row.

        Parameters
        ----------
        row: Row
            The row.

        Returns
        -------
        dict[str, float | str]
            The value of each feature.

        """
        return dict(zip(self.training.names, row.tolist(), strict=True))


@attrs.frozen
class Case:
    """One person of a group, with what the person cannot change.

    Attributes
    ----------
    group: str
        The group.
    key: str
        The name of the case.
    problem: Problem
        The model.
    row: Row
        The person.
    locked: tuple[str, ...]
        The features that the person cannot change.
    fewest: int
        The size of the smallest answer, which the exact solver finds.
    asks_for_reason: bool
        Whether the task is a sufficient reason. The task of every other group is a change of the class.

    """

    group: str
    key: str
    problem: Problem
    row: Row
    locked: tuple[str, ...]
    fewest: int
    asks_for_reason: bool = False

    def judge(self, reply: Mapping[str, JSON]) -> dict[str, float]:
        """Check an answer against the model.

        Parameters
        ----------
        reply: Mapping[str, JSON]
            The object that the reader found in the text.

        Returns
        -------
        dict[str, float]
            The scores, each 0 or 1. ``valid`` is the one that the plan tests.

        """
        return self._judge_reason(reply) if self.asks_for_reason else self._judge_changes(reply)

    def _judge_changes(self, reply: Mapping[str, JSON]) -> dict[str, float]:
        changes = reply.get("changes")
        # a parsed reply is untyped, so narrow it once here
        named = changes if isinstance(changes, Mapping) else {}
        row = apply_changes(self.problem.training, self.row, named)
        locked = {plain_name(name) for name in self.locked}
        if row is None or not named or locked & {plain_name(name) for name in named}:
            return {"valid": 0.0, "fewest": 0.0}
        found, before = self.problem.predict(row), self.problem.predict(self.row)
        valid = found != before if self.problem.goal is None else found == self.problem.goal
        return {"valid": float(valid), "fewest": float(valid and len(named) == self.fewest)}

    def _judge_reason(self, reply: Mapping[str, JSON]) -> dict[str, float]:
        features = reply.get("features")
        positions = {plain_name(name): place for place, name in enumerate(self.problem.training.names)}
        # a parsed reply is untyped, so narrow it once here
        named = {plain_name(str(name)) for name in features} if isinstance(features, list) else set()
        if not named or not named <= positions.keys():
            return {"valid": 0.0, "fewest": 0.0, "sufficient": 0.0}
        bounds = Bounds.of(self.problem.model)
        chosen = [positions[name] for name in named]
        sufficient = bounds.keeps_class(self.row, chosen)
        # the set of all features is always sufficient, so a reason must also have no feature that it can lose
        spare = any(bounds.keeps_class(self.row, [other for other in chosen if other != one]) for one in chosen)
        valid = sufficient and not spare
        return {
            "valid": float(valid),
            "fewest": float(valid and len(chosen) == self.fewest),
            "sufficient": float(sufficient),
        }


@attrs.frozen
class Group:
    """One condition: how to make its model, which rows it takes, and how many changes a row needs.

    Attributes
    ----------
    problem: Callable[[], tuple[Problem, Row]]
        A function that makes the model and the test rows.
    asks_for_reason: bool
        Whether the task is a sufficient reason.
    least_changes: int
        The fewest changes that a row must need.
    near_zero: bool
        Whether a row must lie near the limit between the classes, in either class.
    locks: bool
        Whether the person cannot change the immutable features of the dataset and the features of the best plan.
    moves_pair: bool
        Whether the best plan must change a feature of a pair term.

    """

    problem: Callable[[], tuple[Problem, Row]]
    asks_for_reason: bool = False
    least_changes: int = 1
    near_zero: bool = False
    locks: bool = False
    moves_pair: bool = False


def _binary(dataset: str, pairs: int = 0) -> tuple[Problem, Row]:
    data = split(load(dataset))
    return Problem.of(dataset, fitted(dataset, data, pairs=pairs), data.training), data.test.rows


def _wines() -> tuple[Problem, Row]:
    data = read_task(WINES)
    order = np.random.default_rng(SEED).permutation(len(data.target))
    training, test = order[:FIT_ROWS], order[FIT_ROWS:]
    labels: npt.NDArray[np.str_] = np.array(CLASSES)[np.digitize(data.target, QUALITY_CUTS)]
    rows = data.rows.astype(object)
    table = Table(data.names, rows[training], (labels[training] == "good").astype(int), nominal=[], immutable=[])
    model = ExplainableBoostingClassifier(
        feature_names=table.names,
        feature_types=["continuous"] * len(table.names),
        interactions=0,
        random_state=SEED,
        n_jobs=1,
    )
    return Problem.of("wine_quality", model.fit(data.rows[training], labels[training]), table, "good"), rows[test]


GROUPS: Mapping[str, Group] = {
    "pair-terms": Group(lambda: _binary("adult", PAIR_TERMS), moves_pair=True),
    "several-changes": Group(lambda: _binary("heloc"), least_changes=2),
    "locked-features": Group(lambda: _binary("compas"), locks=True),
    "several-classes": Group(_wines),
    "sufficient-reason": Group(lambda: _binary("taiwan"), asks_for_reason=True),
    "margin-near-zero": Group(lambda: _binary("lending-club"), near_zero=True),
}


def _in_scope(group: Group, problem: Problem, rows: Row) -> Row:
    if problem.goal is not None:
        return rows[problem.model.predict(rows) != problem.goal]
    if group.asks_for_reason:
        return rows
    scores = problem.model.decision_function(rows)
    return rows[np.abs(scores) < NEAR_ZERO] if group.near_zero else rows[scores <= 0]


def _case(name: str, group: Group, problem: Problem, row: Row) -> Case | None:
    """Make the case of a row.

    Returns
    -------
    Case | None
        The case, or ``None`` for a row that the rules of the group keep out.

    """
    if problem.class_in_text(row) != problem.predict(row):
        return None
    key, locked = case_key(problem.dataset, row), ()
    facts = problem.facts(row)
    if group.asks_for_reason:
        reason = facts.sufficient_reason
        return None if reason is None else Case(name, key, problem, row, (), len(reason.features), asks_for_reason=True)
    if group.locks and facts.counterfactuals:
        best = {change.feature for change in facts.counterfactuals[0].changes}
        locked = tuple(sorted(best | set(problem.training.immutable)))
        facts = problem.facts(row, locked)
    if not facts.counterfactuals:
        return None
    changed = {change.feature for change in facts.counterfactuals[0].changes}
    names = problem.training.names
    paired = {names[place] for term in problem.model.term_features_ if len(term) > 1 for place in term}
    if len(changed) < group.least_changes or (group.moves_pair and not changed & paired):
        return None
    return Case(name, key, problem, row, locked, len(changed))


def choose_cases(name: str, count: int, *, part: Part, seen: Collection[str]) -> list[Case]:
    """Take the first cases of a group.

    Parameters
    ----------
    name: str
        A key of ``GROUPS``.
    count: int
        The number of cases.
    part: Part
        Development cases for a rehearsal, or held-out ones for a plan.
    seen: Collection[str]
        The names of the cases that an LLM answered about.

    Returns
    -------
    list[Case]
        The cases.

    """
    warnings.filterwarnings("ignore")
    group = GROUPS[name]
    problem, rows = group.problem()
    found: dict[str, Case] = {}

    def fitting() -> Iterator[Row]:
        for row in _in_scope(group, problem, rows):
            case = _case(name, group, problem, row)
            if case is not None:
                found[case.key] = case
                yield row

    chosen = choose(problem.dataset, fitting(), count, part=part, seen=seen)
    return [found[case_key(problem.dataset, row)] for row in chosen]


def all_cases(groups: Mapping[str, int], *, part: Part, seen: Collection[str]) -> list[Case]:
    """Take the cases of several groups.

    Parameters
    ----------
    groups: Mapping[str, int]
        The number of cases of each group.
    part: Part
        The part of the rows.
    seen: Collection[str]
        The names of the cases that an LLM answered about.

    Returns
    -------
    list[Case]
        The cases of the first group, then those of the next one.

    """
    return list(
        itertools.chain.from_iterable(
            choose_cases(name, count, part=part, seen=seen) for name, count in groups.items()
        ),
    )
