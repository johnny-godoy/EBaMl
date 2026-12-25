"""The methods that make a recourse plan: EBaMl, GAM Coach and the two model-agnostic methods of DiCE.

Each method gets the same EBM, the same person and the same distance, and gives whole rows back. ``recourse.py``
scores the rows against the model, so no score rests on what a method says about its own plan.
"""

import types
import typing
from collections.abc import Callable, Mapping, Sequence

import attrs
import dice_ml
import numpy as np
import numpy.typing as npt
import polars as pl
from gamcoach.gamcoach import GAMCoach

from benchmark.comparison.recourse_scores import Method, Row
from benchmark.comparison.tables import SEED, Rows, Table
from ebaml import CostStrategy, EBMGraph, LocalOptions, MipCover, RecourseOptions, UnitCost, compute_local_facts
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor
from ebaml.local.fact_features import Feature

# a bin of the instance can touch the value of the instance, and a cost must be above zero
SMALLEST_COST = 1e-9
# the shortcut accepts a plan that costs at most this share more than the cheapest one
SHORTCUT_EXTRA_COST = 0.05

type Model = ExplainableBoostingClassifier | ExplainableBoostingRegressor


@attrs.frozen
class Task:
    """What every method gets.

    Attributes
    ----------
    model: ExplainableBoostingClassifier
        The model to explain.
    training: Table
        The training rows.
    deviations: Mapping[str, float]
        The scale of each continuous feature in the distance.
    plans: int
        How many plans to ask for.
    immutable: Sequence[str]
        The features that a plan must not change.
    solver_seconds: float
        The time limit of the solver of EBaMl for one person.
    missing_below: float | None
        The least real value of the data, if a plan must not move a feature to one of the codes below it.

    """

    model: ExplainableBoostingClassifier
    training: Table
    deviations: Mapping[str, float]
    plans: int = 1
    immutable: Sequence[str] = ()
    solver_seconds: float = 10
    missing_below: float | None = None

    @property
    def missing_codes(self) -> dict[str, list[float]]:
        """The codes of missing records of each feature that has them."""
        if self.missing_below is None:
            return {}
        columns = {
            name: np.unique(self.training.rows[:, self.training.names.index(name)].astype(float))
            for name in self.training.continuous
        }
        return {
            name: values[values < self.missing_below].tolist()
            for name, values in columns.items()
            if values[0] < self.missing_below
        }

    @property
    def ranges(self) -> dict[str, list[float]] | None:
        """The range of the real values of each feature with codes, in the form of GAM Coach and DiCE."""
        return {
            name: [
                typing.cast("float", self.missing_below),
                float(self.training.rows[:, self.training.names.index(name)].astype(float).max()),
            ]
            for name in self.missing_codes
        } or None


def deviations(training: Table) -> dict[str, float]:
    """Compute the median absolute deviation of each continuous feature.

    Parameters
    ----------
    training: Table
        The training rows.

    Returns
    -------
    dict[str, float]
        The deviation, or 1 if it is 0, as in GAM Coach and in DiCE.

    """
    result: dict[str, float] = {}
    for name in training.continuous:
        values = training.rows[:, training.names.index(name)].astype(float)
        result[name] = float(np.median(np.abs(values - np.median(values)))) or 1.0
    return result


def nearest_value(value: float, low: float, high: float) -> float:
    """Find the value of a bin ``[low, high)`` that is the nearest to a value.

    Parameters
    ----------
    value: float
        The value.
    low: float
        The lower end, which belongs to the bin.
    high: float
        The upper end, which belongs to the next bin.

    Returns
    -------
    float
        The nearest value of the bin.

    """
    if value < low:
        return low
    return value if value < high else float(np.nextafter(high, -np.inf))


@attrs.frozen
class NearestValueCost:
    """The distance of GAM Coach (appendix A.3) with the naive distance for categories (appendix A.9).

    A change of a continuous feature costs the distance to the nearest value of the new bin, divided by the median
    absolute deviation. A change of a category costs 1.
    """

    deviations: Mapping[str, float]

    def costs(self, features: Sequence[Feature]) -> list[list[float]]:
        """Give each bin its distance from the instance.

        Parameters
        ----------
        features: Sequence[Feature]
            The features of the instance.

        Returns
        -------
        list[list[float]]
            The cost of each bin of each feature.

        """
        return [self._feature_costs(feature) for feature in features]

    def _feature_costs(self, feature: Feature) -> list[float]:
        if feature.name not in self.deviations:
            return [1.0] * len(feature.graph.x_vals)
        bins = typing.cast("Sequence[tuple[float, float]]", feature.graph.x_vals)
        value, deviation = float(feature.value), self.deviations[feature.name]
        distances = [abs(nearest_value(value, low, high) - value) / deviation for low, high in bins]
        return [max(distance, SMALLEST_COST) for distance in distances]

    @staticmethod
    def describe() -> str:
        """Put the strategy in words.

        Returns
        -------
        str
            The words.

        """
        return "each change costs the distance to the nearest value of the new bin"


def planner(
    model: Model,
    names: Sequence[str],
    options: LocalOptions,
    lowest: Mapping[str, float] | None = None,
) -> Method:
    """Make the method of EBaMl for a set of options.

    Parameters
    ----------
    model: Model
        The model to explain.
    names: Sequence[str]
        The names of the features.
    options: LocalOptions
        The options of the explanation.
    lowest: Mapping[str, float] | None
        The least real value of a feature with codes of missing records, for a bin that holds a code and real values.

    Returns
    -------
    Method
        The method. A row takes the value of the new bin that is the nearest to its own.

    """
    graphs = [EBMGraph.from_ebm(model, index) for index, _ in enumerate(names)]

    def make(person: Row) -> list[Row]:
        facts = compute_local_facts(model, dict(zip(names, person, strict=True)), options)
        plans = []
        for plan in facts.counterfactuals:
            row = person.copy()
            for change in plan.changes:
                position = names.index(change.feature)
                target = graphs[position].x_vals[change.to_bin]
                if isinstance(target, str):
                    row[position] = target
                    continue
                low, high = target
                low = max(low, (lowest or {}).get(change.feature, -np.inf))
                row[position] = nearest_value(float(person[position]), low, high)
            plans.append(row)
        return plans

    return make


def _ebaml(
    task: Task,
    costs: CostStrategy,
    *,
    min_support: float = 0.0,
    accepted_by_bags: bool = False,
    extra_cost: float = 0.0,
) -> Method:
    # the limit is for one person, and the search runs once for each plan; the bags leave half of it to the other work
    seconds = task.solver_seconds / task.plans / (2 if accepted_by_bags else 1)
    options = LocalOptions(
        confidence_level=0.0,
        min_support=min_support,
        # the comparison times the plan, and the completions are another explanation
        max_steps=1,
        n_samples=1,
        search=MipCover(time_limit=seconds, extra_cost=extra_cost),
        recourse=RecourseOptions(
            immutable=task.immutable,
            missing_codes=task.missing_codes,
            costs=costs,
            plans=task.plans,
            accepted_by_bags=accepted_by_bags,
        ),
    )
    lowest = {name: low for name, (low, _) in (task.ranges or {}).items()}
    return planner(task.model, task.training.names, options, lowest)


def _ebaml_exact(task: Task) -> Method:
    return _ebaml(task, NearestValueCost(task.deviations))


def _ebaml_robust(task: Task, *, extra_cost: float = 0.0) -> Method:
    costs = NearestValueCost(task.deviations)
    return _ebaml(task, costs, min_support=0.01, accepted_by_bags=True, extra_cost=extra_cost)


def _ebaml_robust_shortcut(task: Task) -> Method:
    return _ebaml_robust(task, extra_cost=SHORTCUT_EXTRA_COST)


def _ebaml_fewest(task: Task) -> Method:
    return _ebaml(task, UnitCost())


def _gam_coach(task: Task) -> Method:
    training = task.training
    coach = GAMCoach(task.model, training.rows, cont_mads=dict(task.deviations), adjust_cat_distance=False)
    features = [name for name in training.names if name not in task.immutable]

    def make(person: Row) -> list[Row]:
        # the weight 1 turns off the scaling of the categories, as in the comparison of the paper
        found = coach.generate_cfs(
            person,
            total_cfs=task.plans,
            features_to_vary=features,
            feature_ranges=task.ranges,
            categorical_weight=1.0,
            verbose=0,
        )
        frame = found.to_df() if found.solutions else None
        return [] if frame is None else [np.array(row, dtype=object) for row in frame[training.names].to_numpy()]

    return make


class _Frame(typing.Protocol):
    """The two methods of the pandas frame that DiCE passes."""

    def __getitem__(self, names: list[str], /) -> "_Frame": ...

    def to_numpy(self, *, dtype: type) -> Rows: ...


class FramePredictor:
    """The EBM behind the interface of scikit-learn that DiCE calls, with a data frame as its input."""

    def __init__(self, model: Model, names: Sequence[str]) -> None:
        """Keep the model and the order of its columns.

        Parameters
        ----------
        model: Model
            The model.
        names: Sequence[str]
            The names of the columns.

        """
        self.model = model
        self.names = list(names)

    def predict(self, frame: _Frame) -> npt.NDArray[np.int_]:
        """Predict the class of each row.

        Returns
        -------
        npt.NDArray[np.int_]
            The classes.

        """
        return typing.cast("npt.NDArray[np.int_]", self.model.predict(frame[self.names].to_numpy(dtype=object)))

    def predict_proba(self, frame: _Frame) -> npt.NDArray[np.float64]:
        """Predict the probability of each class.

        Returns
        -------
        npt.NDArray[np.float64]
            One row for each person and one column for each class.

        """
        rows = frame[self.names].to_numpy(dtype=object)
        return typing.cast("npt.NDArray[np.float64]", self.model.predict_proba(rows))


def frame_of(names: Sequence[str], rows: Rows, nominal: Sequence[str]) -> pl.DataFrame:
    """Make a frame with a text column for each nominal feature.

    Parameters
    ----------
    names: Sequence[str]
        The names of the columns.
    rows: Rows
        The rows.
    nominal: Sequence[str]
        The nominal features.

    Returns
    -------
    pl.DataFrame
        The frame.

    """
    return pl.DataFrame({
        name: rows[:, index].astype(str if name in nominal else float) for index, name in enumerate(names)
    })


def _dice(task: Task, algorithm: str) -> Method:
    training = task.training
    frame = frame_of(training.names, training.rows, training.nominal).with_columns(label=pl.Series(training.labels))
    data = dice_ml.Data(dataframe=frame.to_pandas(), continuous_features=training.continuous, outcome_name="label")
    model = dice_ml.Model(model=FramePredictor(task.model, training.names), backend="sklearn")
    explainer = dice_ml.Dice(data, model, method=algorithm)
    features = [name for name in training.names if name not in task.immutable]

    def make(person: Row) -> list[Row]:
        query = frame_of(training.names, person.reshape(1, -1), training.nominal).to_pandas()
        # the genetic algorithm of DiCE draws from the global generator of numpy
        np.random.seed(SEED)  # ruff: ignore[numpy-legacy-random] -- DiCE reads the global generator only
        found = explainer.generate_counterfactuals(
            query,
            total_CFs=task.plans,
            desired_class="opposite",
            features_to_vary=features,
            permitted_range=task.ranges,
            verbose=False,
        )
        plans = found.cf_examples_list[0].final_cfs_df
        return [] if plans is None else [np.array(row, dtype=object) for row in plans[training.names].to_numpy()]

    return make


def _dice_genetic(task: Task) -> Method:
    return _dice(task, "genetic")


def _dice_tree(task: Task) -> Method:
    return _dice(task, "kdtree")


# each method by its key in the results; a new method is a new function and a new row
METHODS: Mapping[str, Callable[[Task], Method]] = types.MappingProxyType({
    "ebaml": _ebaml_exact,
    "ebaml-robust": _ebaml_robust,
    "ebaml-robust-shortcut": _ebaml_robust_shortcut,
    "ebaml-fewest": _ebaml_fewest,
    "gam-coach": _gam_coach,
    "dice-genetic": _dice_genetic,
    "dice-kdtree": _dice_tree,
})
