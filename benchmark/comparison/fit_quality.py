"""The accuracy of the model that EBaMl explains, against black boxes, on the tabular benchmark of Grinsztajn et al.

EBaMl fits no model. This suite checks the premise of every other one: that a person who chooses an EBM, so that EBaMl
can explain it, gives up little accuracy. Each model runs with the default settings of its package.
"""

import csv
import io
import itertools
import time
import warnings
from collections.abc import Callable, Mapping
from typing import Protocol

import attrs
import numpy as np
import numpy.typing as npt
import xgboost
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark.comparison.datasets import TABULAR_BENCHMARK, read_source
from benchmark.comparison.jobs import run_jobs, write_results
from ebaml.core.ebm_classes import ExplainableBoostingClassifier, ExplainableBoostingRegressor

TRAINING_ROWS = 5000
TEST_ROWS = 5000
SEEDS = (0, 1, 2)
# the files of the numerical part of the benchmark with at most 26 features, with the SHA-256 of each
TASKS: Mapping[str, str] = {
    "clf_num/MagicTelescope": "67d05a42c20136481420e4df91722e6057a71e992b2fa83e6099a693e3d3d26e",
    "clf_num/bank-marketing": "3433fecd416ce949692442882669881746e8a6b24b904a5f808cdcb196443e7e",
    "clf_num/california": "0aeeed42d3a451767b44c8f8af6973eb9874a58c5bbe5a3732fb526f926a35be",
    "clf_num/credit": "22a759296600c39a56884dafd84eb346be018c537ff096adc8c2ae7e0520f2a9",
    "clf_num/default-of-credit-card-clients": "186ec333a9d81da4f62d66ff5ea17e1fa8dcf14b0e95be94fe95c04af3502c5f",
    "clf_num/electricity": "d6005007c4b1f7ba88cf91cb1f231969cce3e49c98d445338c0ab0342ead5d7e",
    "clf_num/eye_movements": "46b2b7749acc21a3838b55e21df1838916b2da128fe80d05b7cbff987f3f8135",
    "clf_num/heloc": "656c893ddc6447de22786db47ce79530ac607c772b326f396bb11768ef25cd91",
    "clf_num/house_16H": "5e266b8534c894c805a40c413da05e02ac989a7b6d6a6b8bbeb6ca6c48e1d09c",
    "clf_num/pol": "29b47a780c3b4b746dbd2f93648cfc2b20a97649fe82b2fe9ffae64e08de75b1",
    "reg_num/Bike_Sharing_Demand": "b2937bf530822ac4c64189e2e401e1e3dd11636243f7d971bac265f7402a9237",
    "reg_num/Brazilian_houses": "f69669170ea4d52ceace102cc384ae3c3af1162c06a9138e1282d05278335947",
    "reg_num/MiamiHousing2016": "cef8279f1feda2528bb76ac7a997eaf7f2b9f1de10c1a33c7b0e3f1c91fa6078",
    "reg_num/abalone": "5c61a3fb40d36dc0f61a20ac84c1d03b4974ab29183ef16bfcaabc2b10bdcbbd",
    "reg_num/cpu_act": "27c53365c8067ecfa273191c8b065946ec9519358d27cc753c64cee884400324",
    "reg_num/elevators": "07c912ee2e9718ab0ae7783ea8751d4fa74417b7c5e90c991a66e2adcf894cb8",
    "reg_num/house_sales": "4716a05f7dc26511d5a4675a467943e8dd67e547b64c4ac36b1b4dfbdb47ce00",
    "reg_num/wine_quality": "676ad3f1ff02fa4dc26d43d4af84a6dc165fd1801742f7db1ec706fcaa77acb2",
    "reg_num/sulfur": "96ee1b36004a8da66d562b59db89fdd4689e2627dc7fba5c7aafe0ac259da45b",
    "reg_num/diamonds": "f468dbda6e6b870180e02077e4d4b0c3c8aab82a82b2e7e20b1af268ab0351cd",
}

type Numbers = npt.NDArray[np.float64]


class Estimator(Protocol):
    """A model of scikit-learn, interpret or xgboost."""

    def fit(self, rows: Numbers, target: Numbers, /) -> "Estimator":
        """Fit the model."""
        ...

    def predict(self, rows: Numbers, /) -> Numbers:
        """Predict the target."""
        ...

    def predict_proba(self, rows: Numbers, /) -> Numbers:
        """Predict the probability of each class. Only a classifier has it."""
        ...


CLASSIFIERS: Mapping[str, Callable[[int], Estimator]] = {
    "ebm": lambda seed: ExplainableBoostingClassifier(random_state=seed, n_jobs=1),
    "ebm-main-effects": lambda seed: ExplainableBoostingClassifier(interactions=0, random_state=seed, n_jobs=1),
    "xgboost": lambda seed: xgboost.XGBClassifier(random_state=seed, n_jobs=1),
    "random-forest": lambda seed: RandomForestClassifier(random_state=seed, n_jobs=1),
    "linear": lambda _seed: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}
REGRESSORS: Mapping[str, Callable[[int], Estimator]] = {
    "ebm": lambda seed: ExplainableBoostingRegressor(random_state=seed, n_jobs=1),
    "ebm-main-effects": lambda seed: ExplainableBoostingRegressor(interactions=0, random_state=seed, n_jobs=1),
    "xgboost": lambda seed: xgboost.XGBRegressor(random_state=seed, n_jobs=1),
    "random-forest": lambda seed: RandomForestRegressor(random_state=seed, n_jobs=1),
    "linear": lambda _seed: make_pipeline(StandardScaler(), RidgeCV()),
}


@attrs.frozen
class Fit:
    """The score of one fit.

    Attributes
    ----------
    task: str
        The file of the benchmark.
    model: str
        The model.
    seed: int
        The seed of the split and of the model.
    score: float
        The accuracy of a classifier or the R² of a regressor, as in the benchmark.
    auc: float | None
        The area under the ROC curve of a classifier.
    seconds: float
        The time of the fit on one thread.

    """

    task: str
    model: str
    seed: int
    score: float
    auc: float | None
    seconds: float


@attrs.frozen
class Data:
    """The numbers of a task."""

    rows: Numbers
    target: Numbers


def read_task(task: str) -> Data:
    """Read a file of the benchmark. The last column is the target.

    Parameters
    ----------
    task: str
        A key of ``TASKS``.

    Returns
    -------
    Data
        The features, and the target with 0 and 1 for the classes.

    """
    text = read_source(f"tabular-{task.replace('/', '-')}", f"{TABULAR_BENCHMARK}/{task}.csv", TASKS[task]).decode()
    _, *lines = csv.reader(io.StringIO(text))
    rows = np.array([line[:-1] for line in lines], dtype=float)
    labels = np.array([line[-1] for line in lines])
    target = (labels == np.unique(labels)[1]).astype(float) if task.startswith("clf") else labels.astype(float)
    return Data(rows, target)


def run_job(job: tuple[str, str, int]) -> Fit:
    """Fit one model on one split of one task.

    Parameters
    ----------
    job: tuple[str, str, int]
        The task, the model and the seed.

    Returns
    -------
    Fit
        The score on the test rows.

    """
    warnings.filterwarnings("ignore")
    task, name, seed = job
    data = read_task(task)
    order = np.random.default_rng(seed).permutation(len(data.target))
    # two rows of three train, up to the limit, and the other rows test
    training_count = min(TRAINING_ROWS, len(order) * 2 // 3)
    training, test = order[:training_count], order[training_count:][:TEST_ROWS]
    classifies = task.startswith("clf")
    model = (CLASSIFIERS if classifies else REGRESSORS)[name](seed)
    start = time.perf_counter()
    model.fit(data.rows[training], data.target[training])
    seconds = time.perf_counter() - start
    # interpret returns the classes 0.0 and 1.0 as text
    predicted, truth = np.asarray(model.predict(data.rows[test])).astype(float), data.target[test]
    if not classifies:
        return Fit(task, name, seed, float(r2_score(truth, predicted)), None, seconds)
    auc = float(roc_auc_score(truth, model.predict_proba(data.rows[test])[:, 1]))
    return Fit(task, name, seed, float(accuracy_score(truth, predicted)), auc, seconds)


@attrs.frozen
class TaskSummary:
    """The mean scores of each model on one task, by the name of the model."""

    task: str
    features: int
    rows: int
    scores: dict[str, float]
    spreads: dict[str, float]
    aucs: dict[str, float]
    seconds: dict[str, float]


def summarize(task: str, fits: list[Fit]) -> TaskSummary:
    """Average the fits of one task.

    Parameters
    ----------
    task: str
        The task.
    fits: list[Fit]
        Every fit of the suite.

    Returns
    -------
    TaskSummary
        The means over the seeds, and the standard deviations of the scores.

    """
    data = read_task(task)
    own = {name: [fit for fit in fits if (fit.task, fit.model) == (task, name)] for name in CLASSIFIERS}
    return TaskSummary(
        task=task,
        features=data.rows.shape[1],
        rows=len(data.target),
        scores={name: float(np.mean([fit.score for fit in group])) for name, group in own.items()},
        spreads={name: float(np.std([fit.score for fit in group], ddof=1)) for name, group in own.items()},
        aucs={
            name: float(np.mean([fit.auc for fit in group if fit.auc is not None]))
            for name, group in own.items()
            if group[0].auc is not None
        },
        seconds={name: float(np.median([fit.seconds for fit in group])) for name, group in own.items()},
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
    fits = run_jobs(run_job, list(itertools.product(TASKS, CLASSIFIERS, SEEDS)), workers=workers, progress=progress)
    write_results("fit_quality", [summarize(task, fits) for task in TASKS], raw=fits)
