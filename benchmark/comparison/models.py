"""The fitted EBMs of the comparison, fitted once and saved with skops.

Every suite explains the same model of a dataset, so a difference between two methods never comes from the model. Git
ignores the directory of the saved models. Remove it after a change of ``tables.py`` or ``datasets.py``.
"""

import itertools
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import skops.io

from benchmark.comparison.datasets import load
from benchmark.comparison.tables import SEED, Split, fit, split
from ebaml.core.ebm_classes import ExplainableBoostingClassifier

MODEL_DIR = Path(__file__).resolve().parent / ".models"
# skops loads only the types that the caller names
_TRUSTED_TYPES = [f"{ExplainableBoostingClassifier.__module__}.{ExplainableBoostingClassifier.__qualname__}"]


def model_path(name: str, *, pairs: int, refit: int) -> Path:
    """Name the file of a model.

    Parameters
    ----------
    name: str
        The dataset.
    pairs: int
        The number of pair terms.
    refit: int
        0 for the model itself, or the number of the refit on a bootstrap sample.

    Returns
    -------
    Path
        The path in the model directory.

    """
    return MODEL_DIR / f"{name}-pairs{pairs}-refit{refit}.skops"


def fitted(name: str, data: Split, *, pairs: int = 0, refit: int = 0) -> ExplainableBoostingClassifier:
    """Load the model of a dataset, or fit and save it.

    Parameters
    ----------
    name: str
        The dataset.
    data: Split
        The rows of the dataset.
    pairs: int
        The number of pair terms.
    refit: int
        0 for the model of the training rows. Another number fits a bootstrap sample of them, with that number as seed.

    Returns
    -------
    ExplainableBoostingClassifier
        The model.

    """
    path = model_path(name, pairs=pairs, refit=refit)
    if path.exists():
        model: ExplainableBoostingClassifier = skops.io.load(path, trusted=_TRUSTED_TYPES)
        return model
    training = data.training
    if refit:
        size = len(training.labels)
        training = training.take(np.random.default_rng(SEED + refit).integers(0, size, size))
    model = fit(training, interactions=pairs, seed=SEED + refit)
    MODEL_DIR.mkdir(exist_ok=True)
    partial = path.with_suffix(".partial")
    skops.io.dump(model, partial)
    partial.replace(path)
    return model


def fit_job(job: tuple[str, int, int]) -> None:
    """Fit and save one model.

    Parameters
    ----------
    job: tuple[str, int, int]
        The dataset, the number of pair terms and the number of the refit.

    """
    name, pairs, refit = job
    if not model_path(name, pairs=pairs, refit=refit).exists():
        fitted(name, split(load(name)), pairs=pairs, refit=refit)


def fit_jobs(names: Sequence[str], *, pairs: int = 0, refits: int = 0) -> list[tuple[str, int, int]]:
    """List the jobs that fit the models of a suite.

    Parameters
    ----------
    names: Sequence[str]
        The datasets.
    pairs: int
        The number of pair terms.
    refits: int
        The number of refits on bootstrap samples.

    Returns
    -------
    list[tuple[str, int, int]]
        One job for each model.

    """
    return [(name, pairs, refit) for name, refit in itertools.product(names, range(refits + 1))]
