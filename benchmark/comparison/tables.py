"""A table of a dataset, its split, and the EBM that the methods explain."""

import attrs
import numpy as np
import numpy.typing as npt
from interpret import develop

from ebaml.core.ebm_classes import ExplainableBoostingClassifier

# The flag of AVX2 in ``Native.AccelerationFlags_AVX2`` of interpret, which is private.
AVX2 = 2
# interpret fits an EBM with the widest vector instructions of the processor. AVX-512 and AVX2 round differently, so two
# machines fit two models, and a second run cannot repeat the scores. Each suite imports this module in each process, so
# each fit of the comparison uses AVX2, which every x86-64 runner of CI has.
develop.set_option("acceleration", AVX2)
SEED = 0
TEST_SHARE = 0.2
# An EBM of 8000 rows fits in seconds, and the refits of the robustness check need many of them.
MAX_TRAINING_ROWS = 8000

type Rows = npt.NDArray[np.object_]


@attrs.frozen
class Table:
    """The rows of a dataset.

    Attributes
    ----------
    names: list[str]
        The names of the features, in the order of the columns.
    rows: Rows
        One row for each person: a ``float`` for a continuous feature and a ``str`` for a nominal one.
    labels: npt.NDArray[np.int_]
        1 for the favourable outcome.
    nominal: list[str]
        The nominal features.
    immutable: list[str]
        The features that a person cannot change.

    """

    names: list[str]
    rows: Rows
    labels: npt.NDArray[np.int_]
    nominal: list[str]
    immutable: list[str]

    @property
    def continuous(self) -> list[str]:
        """The continuous features."""
        return [name for name in self.names if name not in self.nominal]

    def take(self, positions: npt.NDArray[np.int_]) -> "Table":
        """Select rows.

        Parameters
        ----------
        positions: npt.NDArray[np.int_]
            The positions of the rows.

        Returns
        -------
        Table
            The table with these rows.

        """
        return attrs.evolve(self, rows=self.rows[positions], labels=self.labels[positions])


@attrs.frozen
class Split:
    """The training rows and the test rows of a dataset."""

    training: Table
    test: Table


def split(table: Table, seed: int = SEED) -> Split:
    """Split a table at random, and keep the test rows whose categories the training rows hold.

    Parameters
    ----------
    table: Table
        The table.
    seed: int
        The seed of the split.

    Returns
    -------
    Split
        At most ``MAX_TRAINING_ROWS`` training rows, and the test rows.

    """
    order = np.random.default_rng(seed).permutation(len(table.labels))
    test_count = int(TEST_SHARE * len(order))
    training = table.take(order[test_count:][:MAX_TRAINING_ROWS])
    test = table.take(order[:test_count])
    known = np.ones(len(test.labels), dtype=bool)
    for name in table.nominal:
        column = table.names.index(name)
        known &= np.isin(test.rows[:, column].astype(str), training.rows[:, column].astype(str))
    return Split(training, test.take(np.flatnonzero(known)))


def fit(table: Table, *, interactions: int = 0, seed: int = SEED) -> ExplainableBoostingClassifier:
    """Fit the EBM of a table.

    Parameters
    ----------
    table: Table
        The training rows.
    interactions: int
        The number of pair terms.
    seed: int
        The seed of the fit.

    Returns
    -------
    ExplainableBoostingClassifier
        The fitted model.

    """
    types = ["nominal" if name in table.nominal else "continuous" for name in table.names]
    model = ExplainableBoostingClassifier(
        feature_names=table.names,
        feature_types=types,
        interactions=interactions,
        random_state=seed,
        n_jobs=1,
    )
    return model.fit(table.rows, table.labels)
