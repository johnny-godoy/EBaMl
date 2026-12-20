"""Tests for the outputs and the normalization of the scores of a graph."""

import numpy as np
import pytest

from ebaml.core.custom_types import Normalization
from ebaml.core.exceptions import EBMGraphShapeError, InvalidOptionError, UnsupportedModelError
from ebaml.graphs.graph_outputs import SelectedOutputs, normalized, select_outputs

SCORES: np.ndarray = np.array([[1.0, 2.0, 6.0], [0.0, 0.0, 3.0]])
STDS: np.ndarray = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])


def test_one_output_keeps_the_scores() -> None:
    selected = select_outputs(["yes"], "age", np.array([1.0, 2.0]), np.array([0.1, 0.2]), None)
    assert isinstance(selected, SelectedOutputs)
    assert (selected.scores.tolist(), selected.stds.tolist(), selected.classes) == ([1.0, 2.0], [0.1, 0.2], [])


def test_one_output_rejects_a_choice_of_classes() -> None:
    with pytest.raises(UnsupportedModelError, match="graph of age has one output"):
        select_outputs(["yes"], "age", np.array([1.0]), np.array([0.1]), ["yes"])


def test_several_outputs_are_centred_over_the_classes_and_selected_in_order() -> None:
    selected = select_outputs(["a", "b", "c"], "age", SCORES, STDS, ["c", "a", "c"])
    assert selected.classes == ["c", "a"]
    assert selected.scores.tolist() == [[3.0, -2.0], [2.0, -1.0]]
    assert selected.stds.tolist() == [[0.3, 0.1], [0.6, 0.4]]


def test_scores_that_do_not_match_the_outputs_fail() -> None:
    with pytest.raises(EBMGraphShapeError, match=r"The scores of age have the shape \(2, 3\), but the model has 2"):
        select_outputs(["a", "b"], "age", SCORES, STDS, None)


@pytest.mark.parametrize("selection", ["a", [], ["d"]])
def test_a_choice_of_classes_must_name_classes_of_the_model(selection: str | list[str]) -> None:
    with pytest.raises(InvalidOptionError):
        select_outputs(["a", "b", "c"], "age", SCORES, STDS, selection)


@pytest.mark.parametrize(
    ("normalization", "expected"),
    [(Normalization.NONE, [1.0, 2.0, 6.0]), ("z_score", [-2.0, -1.0, 3.0]), ("min_max", [0.0, 1.0, 5.0])],
)
def test_normalized_shifts_every_score_by_one_constant(
    normalization: Normalization | str,
    expected: list[float],
) -> None:
    scores = np.array([1.0, 2.0, 6.0])
    assert normalized(scores, normalization).tolist() == expected
    assert scores.tolist() == [1.0, 2.0, 6.0]


def test_normalized_rejects_an_unknown_normalization() -> None:
    with pytest.raises(InvalidOptionError):
        normalized(np.array([1.0]), "median")
