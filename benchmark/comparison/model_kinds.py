"""Recourse for a regressor and for a multiclass classifier: EBaMl, GAM Coach and DiCE.

The original comparison of GAM Coach covers binary classifiers. Its package also takes a regressor, and DiCE takes both
kinds. A regressor asks for a prediction in the top quarter of the training targets, and the multiclass classifier
asks for its best class.
"""

import itertools
import math
import warnings
from collections.abc import Callable, Mapping

import attrs
import dice_ml
import numpy as np
import numpy.typing as npt
import polars as pl
from gamcoach.gamcoach import GAMCoach

from benchmark.comparison.fit_quality import read_task
from benchmark.comparison.jobs import check_refusals, run_jobs, write_results
from benchmark.comparison.recourse_methods import FramePredictor, Model, NearestValueCost, deviations, planner
from benchmark.comparison.recourse_scores import Judge, Method, MethodRun, Row, Ruler, summarize
from benchmark.comparison.tables import SEED, Table
from ebaml import LocalOptions, RecourseOptions, Threshold
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor

FIT_ROWS = 4000
PEOPLE = 50
LIMIT_SECONDS = 10
# the quarter of the training targets that a person wants to reach
GOAL_SHARE = 0.75
MULTICLASS_TASK = "reg_num/wine_quality"
REGRESSION_TASKS = ("reg_num/abalone", "reg_num/Bike_Sharing_Demand", "reg_num/house_sales")
# a wine is bad up to 5, medium at 6, and good from 7
QUALITY_CUTS = (6, 7)
CLASSES = ("bad", "medium", "good")


@attrs.frozen
class Problem:
    """A model, the outcome that a person wants, and the scale of the distance.

    Attributes
    ----------
    model: Model
        The model.
    training: Table
        The training rows. The label is 1 for the wanted outcome.
    goal: float | None
        The value that the prediction of a regressor must pass, or ``None`` for the class ``good``.
    deviations: Mapping[str, float]
        The scale of each feature.

    """

    model: Model
    training: Table
    goal: float | None
    deviations: Mapping[str, float]

    def predict(self, rows: Row) -> npt.NDArray[np.int_]:
        """Check which rows have the wanted outcome.

        Parameters
        ----------
        rows: Row
            The rows.

        Returns
        -------
        npt.NDArray[np.int_]
            1 for the wanted outcome.

        """
        found = self.model.predict(rows)
        return (found == "good" if self.goal is None else found > self.goal).astype(int)


def make_problem(task: str) -> tuple[Problem, Row]:
    """Fit the model of a task, and find the rows that need recourse.

    Parameters
    ----------
    task: str
        A regression task. The task of the wines becomes a problem with three classes.

    Returns
    -------
    tuple[Problem, Row]
        The problem, and the test rows without the wanted outcome.

    """
    data = read_task(task)
    order = np.random.default_rng(SEED).permutation(len(data.target))
    training, test = order[:FIT_ROWS], order[FIT_ROWS:]
    names = [f"feature_{position}" for position, _ in enumerate(data.rows[0])]
    rows, target = data.rows[training], data.target[training]
    # GAM Coach reads the types from the settings of the model
    settings = {"feature_names": names, "feature_types": ["continuous"] * len(names)}
    settings |= {"interactions": 0, "random_state": SEED, "n_jobs": 1}
    model: Model
    if task == MULTICLASS_TASK:
        goal, wanted = None, target >= QUALITY_CUTS[1]
        classes = np.array(CLASSES)[np.digitize(target, QUALITY_CUTS)]
        model = ExplainableBoostingClassifier(**settings).fit(rows, classes)
    else:
        goal = float(np.quantile(target, GOAL_SHARE))
        wanted = target > goal
        model = ExplainableBoostingRegressor(**settings).fit(rows, target)
    table = Table(names, rows.astype(object), wanted.astype(int), nominal=[], immutable=[])
    problem = Problem(model, table, goal, deviations(table))
    others = data.rows[test].astype(object)
    return problem, others[problem.predict(others) == 0][:PEOPLE]


def _ebaml(problem: Problem) -> Method:
    options = LocalOptions(
        confidence_level=0.0,
        min_support=0.0,
        max_steps=1,
        n_samples=1,
        decision=None if problem.goal is None else Threshold(problem.goal),
        target_class="good" if problem.goal is None else None,
        recourse=RecourseOptions(costs=NearestValueCost(problem.deviations)),
    )
    return planner(problem.model, problem.training.names, options)


def _gam_coach(problem: Problem) -> Method:
    names = problem.training.names
    coach = GAMCoach(problem.model, problem.training.rows, cont_mads=dict(problem.deviations))

    def make(person: Row) -> list[Row]:
        found = coach.generate_cfs(person, target_range=(problem.goal, math.inf), verbose=0)
        return [np.array(row, dtype=object) for row in found.to_df()[names].to_numpy()] if found.solutions else []

    return make


def _dice(problem: Problem) -> Method:
    training = problem.training
    frame = pl.DataFrame(training.rows.astype(float), schema=training.names)
    outcome = problem.model.predict(training.rows)
    regression = problem.goal is not None
    if not regression:
        outcome = np.searchsorted(problem.model.classes_, outcome)
    data = dice_ml.Data(
        dataframe=frame.with_columns(label=pl.Series(outcome)).to_pandas(),
        continuous_features=training.names,
        outcome_name="label",
    )
    predictor = FramePredictor(problem.model, training.names)
    kind = "regressor" if regression else "classifier"
    explainer = dice_ml.Dice(data, dice_ml.Model(model=predictor, backend="sklearn", model_type=kind), method="genetic")
    # a range needs an end, so take one above every prediction
    wanted = (
        {"desired_range": [problem.goal, 2 * float(outcome.max())]}
        if regression
        else {"desired_class": problem.model.classes_.tolist().index("good")}
    )

    def make(person: Row) -> list[Row]:
        query = pl.DataFrame(person.reshape(1, -1).astype(float), schema=training.names).to_pandas()
        np.random.seed(SEED)  # ruff: ignore[numpy-legacy-random] -- the genetic algorithm of DiCE reads the global generator only
        found = explainer.generate_counterfactuals(query, total_CFs=1, verbose=False, **wanted)
        plans = found.cf_examples_list[0].final_cfs_df
        return [] if plans is None else [np.array(row, dtype=object) for row in plans[training.names].to_numpy()]

    return make


METHODS: Mapping[str, Callable[[Problem], Method]] = {
    "ebaml": _ebaml,
    "gam-coach": _gam_coach,
    "dice-genetic": _dice,
}


def run_job(job: tuple[str, str]) -> MethodRun:
    """Run one method on one task.

    Parameters
    ----------
    job: tuple[str, str]
        The task and the key of ``METHODS``.

    Returns
    -------
    MethodRun
        The scored answers.

    """
    warnings.filterwarnings("ignore")
    task, key = job
    problem, people = make_problem(task)
    judge = Judge(problem, [], Ruler(problem.training.names, problem.deviations), [], LIMIT_SECONDS)
    method = METHODS[key](problem)
    kind = "multiclass" if problem.goal is None else "regression"
    answers = [judge.judge(position, person, method) for position, person in enumerate(people)]
    return MethodRun(task, kind, key, answers)


def run(*, workers: int = 4, progress: bool = True) -> None:
    """Run the suite, and write its results.

    Parameters
    ----------
    workers: int
        The number of processes.
    progress: bool
        Whether to show a progress bar.

    """
    # the package of GAM Coach takes no multiclass model
    jobs = [
        *itertools.product(REGRESSION_TASKS, METHODS),
        (MULTICLASS_TASK, "ebaml"),
        (MULTICLASS_TASK, "dice-genetic"),
    ]
    runs = run_jobs(run_job, jobs, workers=workers, progress=progress)
    for found in runs:
        check_refusals(f"{found.method} on {found.dataset}", [answer.error for answer in found.answers])
    summaries = [summarize(run, [rival for rival in runs if rival.dataset == run.dataset]) for run in runs]
    write_results("model_kinds", summaries, raw=runs)
