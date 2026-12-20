"""The outputs and the normalization of the scores of a graph, for the graph of a feature and of a pair term.

A multiclass classifier has one score per class in each bin. ``select_outputs`` centres the scores of each bin over the
classes, and keeps the classes that the caller asks for. ``normalized`` shifts all the scores of a graph by one
constant. Neither step changes the differences between the classes of a bin, so neither changes a prediction.
"""

from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from ebaml.core import kernels
from ebaml.core.custom_types import Normalization
from ebaml.core.exceptions import EBMGraphShapeError, InvalidOptionError, UnsupportedModelError


def _class_columns(names: Sequence[str], selected: Sequence[str] | None) -> list[int]:
    """Find the columns of the selected classes.

    Parameters
    ----------
    names: Sequence[str]
        The names of all the classes, in the order of the columns.
    selected: Sequence[str], optional
        The classes to keep, in the order to show them. If not provided, every class is kept.

    Returns
    -------
    list[int]
        The column of each selected class, without repeats.

    Raises
    ------
    InvalidOptionError
        If a selected class is not a class of the model, the selection is empty, or it is one string.

    """
    if selected is None:
        # nosemgrep: ebaml-no-range-len -- the selection is every position of names, so the positions are the result
        return list(range(len(names)))
    # a string is a sequence of strings too, so without this check "setosa" would select the classes "s", "e", ...
    if isinstance(selected, str):
        msg = f"classes={selected!r} (pass a list of class names)"
        raise InvalidOptionError(msg, names)
    if not selected:
        raise InvalidOptionError(str(list(selected)), names)
    for name in selected:
        if name not in names:
            raise InvalidOptionError(name, names)
    return [names.index(name) for name in dict.fromkeys(selected)]


@attrs.frozen
class SelectedOutputs:
    """The scores and the standard deviations of the selected outputs, with the names of the classes."""

    scores: npt.NDArray[np.float64]
    stds: npt.NDArray[np.float64]
    classes: list[str]


def select_outputs(
    outputs: Sequence[str],
    feature_name: str,
    scores: npt.NDArray[np.float64],
    stds: npt.NDArray[np.float64],
    classes: Sequence[str] | None,
) -> SelectedOutputs:
    """Centre the scores of a multiclass graph over the classes, and keep the selected classes.

    Parameters
    ----------
    outputs: Sequence[str]
        The names of the outputs of the model.
    feature_name: str
        The name of the feature or the term, for the error messages.
    scores: npt.NDArray[np.float64]
        The scores of each bin: one per bin, or one row per bin with one column per output.
    stds: npt.NDArray[np.float64]
        The standard deviations, with the shape of the scores.
    classes: Sequence[str], optional
        The classes to keep, in the order to show them. If not provided, every class is kept.

    Returns
    -------
    SelectedOutputs
        The scores and the standard deviations of the classes to show. A model with one output has no classes.

    Raises
    ------
    EBMGraphShapeError
        If the scores of a bin do not match the outputs of the model.
    UnsupportedModelError
        If ``classes`` is given for a model with one output.

    """
    # a model with several outputs (a multiclass classifier) has one column of scores per output
    columns_per_bin = (len(outputs),) if len(outputs) > 1 else ()
    if scores.shape[1:] != columns_per_bin:
        msg = f"The scores of {feature_name} have the shape {scores.shape}, but the model has {len(outputs)} outputs."
        raise EBMGraphShapeError(msg)
    if not columns_per_bin:
        if classes is not None:
            msg = f"The option classes needs a multiclass classifier, but the graph of {feature_name} has one output."
            raise UnsupportedModelError(msg)
        return SelectedOutputs(scores, stds, [])
    centred = kernels.centre_rows(scores)
    columns = _class_columns(outputs, classes)
    return SelectedOutputs(centred[:, columns], stds[:, columns], [outputs[column] for column in columns])


def normalized(scores: npt.NDArray[np.float64], normalization: Normalization | str) -> npt.NDArray[np.float64]:
    """Shift all the scores of a graph by one constant, the same for all the classes.

    Parameters
    ----------
    scores: npt.NDArray[np.float64]
        The scores, of any shape.
    normalization: Normalization | str
        ``z_score`` subtracts the mean, ``min_max`` the minimum, and ``none`` nothing.

    Returns
    -------
    npt.NDArray[np.float64]
        The shifted scores, in a new array.

    Raises
    ------
    InvalidOptionError.from_enum
        If the normalization is not valid.

    """
    match normalization:
        case Normalization.Z_SCORE:
            constant = np.mean(scores)
        case Normalization.MIN_MAX:
            constant = np.min(scores)
        case Normalization.NONE:
            constant = 0.0
        case _:
            raise InvalidOptionError.from_enum(normalization, Normalization)
    return scores - constant
