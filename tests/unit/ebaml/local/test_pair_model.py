"""Tests of the pair model: the atoms of each feature, the tables of the pair terms and the sums of a margin."""

import attrs
import numpy as np
import pytest

from ebaml.core.ebm_classes import ExplainableBoostingClassifier
from ebaml.core.exceptions import UnsupportedModelError
from ebaml.graphs.model_structure import Pairwise, model_structure
from ebaml.graphs.pair_graph import PairGraph
from ebaml.local import pair_model as pair_model_module
from ebaml.local.fact_features import read_main_effects
from ebaml.local.pair_model import PairwiseModel, Shifts
from tests.unit.ebaml.conftest import frame_of_columns, frame_of_matrix
from tests.unit.ebaml.local.conftest import PAIR_INSTANCE, pair_case

NAMES = list("abc")


def _model(ebm: ExplainableBoostingClassifier) -> PairwiseModel:
    return pair_case(ebm, PAIR_INSTANCE).model


def test_the_atoms_of_a_feature_cut_it_at_the_cuts_of_every_term_that_uses_it(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    model = _model(pair_ebm)
    for index, atoms in enumerate(model.atoms):
        cuts = np.unique(np.concatenate([np.asarray(level) for level in pair_ebm.bins_[index]]))
        assert len(atoms.labels) == len(cuts) + 1
        # an atom lies in one bin of the main effect, and the bins grow with the atoms
        assert np.all(np.diff(atoms.main_bins) >= 0)
        assert atoms.main_bins[atoms.instance] == model.features[index].bin_index


def test_the_instance_lies_in_the_atom_that_holds_its_value(pair_ebm: ExplainableBoostingClassifier) -> None:
    model = _model(pair_ebm)
    for index, name in enumerate(NAMES):
        cuts = np.unique(np.concatenate([np.asarray(level) for level in pair_ebm.bins_[index]]))
        assert model.instance[index] == int(np.searchsorted(cuts, PAIR_INSTANCE[name], side="right"))


def test_the_atom_of_the_instance_is_always_reachable_and_plausible(pair_ebm: ExplainableBoostingClassifier) -> None:
    model = _model(pair_ebm)
    for index, instance_atom in enumerate(model.instance):
        assert model.reachable(index)[instance_atom]
        assert model.plausible(index)[instance_atom]


def test_the_scores_of_an_assignment_are_the_scores_of_the_fitted_model(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    model = _model(pair_ebm)
    probes = [[0, 0, 0], model.instance, [len(atoms.labels) - 1 for atoms in model.atoms], [1, 2, 3]]
    for assignment in probes:
        values = [
            float(np.mean([part for part in (lo, hi) if np.isfinite(part)]))
            for lo, hi in (_interval(atoms.labels[atom]) for atoms, atom in zip(model.atoms, assignment, strict=True))
        ]
        expected = pair_ebm.decision_function(frame_of_matrix(np.array([values]), NAMES))
        scores = model.output_scores(assignment)
        assert scores.scores[0] == pytest.approx(float(np.asarray(expected)[0]))
        assert scores.stds[0] > 0

    # Read the ends of a label like ``[-0.5, 1.25)``, with the ends of the data for an open side.


def _interval(label: str) -> tuple[float, float]:
    low, high = label.strip("[)").split(", ")
    return float(low), float(high)


def test_a_margin_without_shifts_follows_the_scores_and_a_changed_term_moves_by_its_deviation(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    case = pair_case(pair_ebm, PAIR_INSTANCE)
    model = case.model
    margin = case.frame.side.margins[0]
    terms = model.terms(margin.offset(model.intercepts), margin.sign, margin.columns)
    other = [(atom + 1) % len(atoms.labels) for atoms, atom in zip(model.atoms, model.instance, strict=True)]
    plain = Shifts(0.0, 0.0)
    here = model.margin(terms, model.instance, plain)
    there = model.margin(terms, other, plain)
    assert here - there == pytest.approx(
        margin.sign * (model.output_scores(model.instance).scores[0] - model.output_scores(other).scores[0]),
    )
    # a kept term takes the kept shift, and a changed term takes the changed shift
    assert model.margin(terms, model.instance, Shifts(5.0, 0.0)) == pytest.approx(here)
    assert model.margin(terms, other, Shifts(1.0, 0.0)) != pytest.approx(there)
    assert model.margin(terms, model.instance, Shifts(0.0, 1.0)) != pytest.approx(here)


def test_a_pair_cell_is_the_row_and_the_column_of_the_atoms_of_its_features(
    pair_ebm: ExplainableBoostingClassifier,
) -> None:
    model = _model(pair_ebm)
    for table in model.tables:
        cell = table.cell(model.instance)
        assert cell.row == int(table.first_bins[model.instance[table.first]])
        assert cell.column == int(table.second_bins[model.instance[table.second]])


def test_a_category_that_a_pair_term_lacks_is_rejected_with_its_name() -> None:
    rng = np.random.default_rng(3)
    count = 400
    group = rng.choice(["p", "q", "r"], size=count)
    frame = frame_of_columns({"a": rng.normal(size=count), "g": group, "c": rng.normal(size=count)})
    ebm = ExplainableBoostingClassifier(interactions=1, random_state=3, max_bins=6, outer_bags=2).fit(
        frame,
        np.where(group == "p", frame["a"] > 0, frame["c"] > 0).astype(int),
    )
    structure = model_structure(ebm)
    assert isinstance(structure, Pairwise)
    features = read_main_effects(ebm, {"a": 0.0, "g": "p", "c": 0.0}, 0.0)
    graph = PairGraph.from_ebm(ebm, structure.pair_terms[0], use_feature_bounds=False)
    nominal = next(feature for feature in features if feature.name == "g")
    axis = graph.row if graph.row.feature_name == "g" else graph.column
    short = attrs.evolve(axis, x_vals=axis.x_vals[:-1])
    with pytest.raises(UnsupportedModelError, match="no bin for the categories"):
        pair_model_module._nominal_atoms(nominal, [short])
