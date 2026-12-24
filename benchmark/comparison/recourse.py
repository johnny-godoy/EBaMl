"""The recourse comparison: the protocol of GAM Coach (Wang et al., CHI 2023, appendix A.9) on more datasets.

The paper fits an EBM on each dataset, takes the test rows that the model rejects, and asks each method for a plan. It
reports the distance, the number of changed features and the failures. This module adds three measures: whether the
model accepts the row that the method returns, the gap to the shortest valid plan of any method, and the share of the
models refitted on a bootstrap sample that accept the row too.
"""

import itertools
import warnings
from collections.abc import Mapping

from benchmark.comparison.datasets import load
from benchmark.comparison.jobs import run_jobs, write_results
from benchmark.comparison.models import fit_job, fit_jobs, fitted
from benchmark.comparison.recourse_methods import METHODS, Task, deviations
from benchmark.comparison.recourse_scores import Judge, MethodRun, Ruler, summarize
from benchmark.comparison.tables import split

DATASETS = ("german", "adult", "lending-club", "taiwan", "heloc", "compas")
REFITS = 10
PEOPLE = 100
SCENARIOS: Mapping[str, Mapping[str, int]] = {
    # one plan, any feature: the setting of the paper
    "one-plan": {"plans": 1, "limits": 0},
    # one plan that leaves the immutable features alone
    "limits": {"plans": 1, "limits": 1},
    # five plans, as the interface of GAM Coach shows
    "five-plans": {"plans": 5, "limits": 0},
}


def run_job(job: tuple[str, str, str, int]) -> MethodRun:
    """Run one method on the rejected people of one dataset.

    Parameters
    ----------
    job: tuple[str, str, str, int]
        The dataset, the key of ``SCENARIOS``, the key of ``METHODS`` and the most people.

    Returns
    -------
    MethodRun
        The scored answers.

    """
    warnings.filterwarnings("ignore")
    name, scenario, key, people = job
    data = split(load(name))
    model = fitted(name, data)
    refits = [fitted(name, data, refit=refit) for refit in range(1, REFITS + 1)]
    scales = deviations(data.training)
    rejected = data.test.rows[model.predict(data.test.rows) == 0][:people]
    setting = SCENARIOS[scenario]
    immutable = data.training.immutable if setting["limits"] else []
    judge = Judge(model, refits, Ruler(data.training.names, scales), immutable)
    method = METHODS[key](Task(model, data.training, scales, setting["plans"], immutable))
    return MethodRun(
        name,
        scenario,
        key,
        [judge.judge(position, person, method) for position, person in enumerate(rejected)],
    )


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
    run_jobs(fit_job, fit_jobs(DATASETS, refits=REFITS), workers=workers, progress=progress)
    jobs = [(*job, people) for job in itertools.product(DATASETS, SCENARIOS, METHODS)]
    runs = run_jobs(run_job, jobs, workers=workers, progress=progress)
    summaries = [
        summarize(run, [rival for rival in runs if (rival.dataset, rival.scenario) == (run.dataset, run.scenario)])
        for run in runs
    ]
    write_results("recourse", summaries, raw=runs)
