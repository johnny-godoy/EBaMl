"""The recourse comparison: the protocol of GAM Coach (Wang et al., CHI 2023, appendix A.9) on more datasets.

The paper fits an EBM on each dataset, takes the test rows that the model rejects, and asks each method for a plan. It
reports the distance, the number of changed features and the failures. This module adds three measures: whether the
model accepts the row that the method returns, the gap to the shortest valid plan of any method, and the share of the
models refitted on a bootstrap sample that accept the row too.
"""

import itertools
import warnings
from collections.abc import Mapping

import attrs

from benchmark.comparison.datasets import LEAST_REAL_VALUE, load
from benchmark.comparison.jobs import check_refusals, run_jobs, write_results
from benchmark.comparison.models import fit_job, fit_jobs, fitted
from benchmark.comparison.recourse_methods import METHODS, Task, deviations
from benchmark.comparison.recourse_scores import Judge, MethodRun, Ruler, summarize
from benchmark.comparison.tables import split

DATASETS = ("german", "adult", "lending-club", "taiwan", "heloc", "compas")
REFITS = 10
PAIR_TERMS = 5


@attrs.frozen(kw_only=True)
class Scenario:
    """What every method is asked for.

    Attributes
    ----------
    plans: int
        The number of plans for each person.
    limits: bool
        Whether a plan must leave the immutable features alone.
    codes: bool
        Whether a plan must not move a feature to a code of a missing record.
    pairs: int
        The number of pair terms of the model.
    refits: int
        The number of refitted models that check a plan.
    people: int
        The most people of each dataset.
    datasets: tuple[str, ...]
        The datasets.
    limit_seconds: float
        The time limit of one person. The genetic method of DiCE draws candidates until enough of them are valid, and
        it has no limit of its own. The solver of EBaMl gets the same limit, in place of its default of 10 seconds.
    left_out: tuple[str, ...]
        The keys of the methods that do not cover the model, or that answer a question of the other scenarios only.

    """

    plans: int = 1
    limits: bool = False
    codes: bool = False
    pairs: int = 0
    refits: int = REFITS
    people: int = 100
    datasets: tuple[str, ...] = DATASETS
    limit_seconds: float = 10
    left_out: tuple[str, ...] = ()


SCENARIOS: Mapping[str, Scenario] = {
    # one plan, any feature: the setting of the paper
    "one-plan": Scenario(),
    "limits": Scenario(limits=True, left_out=("ebaml-robust-shortcut",)),
    # HELOC is the one dataset with codes of missing records
    "missing-codes": Scenario(codes=True, refits=0, datasets=("heloc",), left_out=("ebaml-robust-shortcut",)),
    # the interface of GAM Coach shows five plans
    "five-plans": Scenario(plans=5),
    # a pair term makes the program a thousand times slower, so this scenario asks fewer people
    "pair-terms": Scenario(
        pairs=PAIR_TERMS,
        refits=0,
        people=20,
        datasets=("german", "diabetes", "compas"),
        limit_seconds=120,
        # EBaMl can ask the bags for a model with no pair term only
        left_out=("ebaml-robust", "ebaml-robust-shortcut"),
    ),
}


def run_job(job: tuple[str, str, str]) -> MethodRun:
    """Run one method on the rejected people of one dataset.

    Parameters
    ----------
    job: tuple[str, str, str]
        The dataset, the key of ``SCENARIOS`` and the key of ``METHODS``.

    Returns
    -------
    MethodRun
        The scored answers.

    """
    warnings.filterwarnings("ignore")
    name, scenario, key = job
    setting = SCENARIOS[scenario]
    data = split(load(name))
    model = fitted(name, data, pairs=setting.pairs)
    refits = [fitted(name, data, refit=refit) for refit in range(1, setting.refits + 1)]
    scales = deviations(data.training)
    rejected = data.test.rows[model.predict(data.test.rows) == 0][: setting.people]
    immutable = data.training.immutable if setting.limits else []
    least = LEAST_REAL_VALUE.get(name)
    judge = Judge(model, refits, Ruler(data.training.names, scales), immutable, setting.limit_seconds, least)
    method = METHODS[key](
        Task(
            model,
            data.training,
            scales,
            setting.plans,
            immutable,
            setting.limit_seconds,
            missing_below=least if setting.codes else None,
        ),
    )
    return MethodRun(
        name,
        scenario,
        key,
        [judge.judge(position, person, method) for position, person in enumerate(rejected)],
    )


def run(*, workers: int = 4, progress: bool = True) -> None:
    """Run the suite, and write its results.

    Parameters
    ----------
    workers: int
        The number of processes.
    progress: bool
        Whether to show a progress bar.

    """
    fits = [
        job
        for scenario in SCENARIOS.values()
        for job in fit_jobs(scenario.datasets, pairs=scenario.pairs, refits=scenario.refits)
    ]
    run_jobs(fit_job, list(dict.fromkeys(fits)), workers=workers, progress=progress)
    jobs = [
        (dataset, name, method)
        for (name, scenario), method in itertools.product(SCENARIOS.items(), METHODS)
        if method not in scenario.left_out
        for dataset in scenario.datasets
    ]
    runs = run_jobs(run_job, jobs, workers=workers, progress=progress)
    for found in runs:
        check_refusals(f"{found.method} on {found.dataset}", [answer.error for answer in found.answers])
    summaries = [
        summarize(run, [rival for rival in runs if (rival.dataset, rival.scenario) == (run.dataset, run.scenario)])
        for run in runs
    ]
    write_results("recourse", summaries, raw=runs)
