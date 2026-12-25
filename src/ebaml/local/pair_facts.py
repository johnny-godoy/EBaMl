"""The local facts of a prediction of a model with pair terms.

``compute_pair_facts`` builds the same ``LocalFacts`` as the additive path, with the search for a counterfactual, the
search for a sufficient reason and the sampling of completions of ``ebaml.local.pair_counterfactuals``,
``ebaml.local.pair_reasons`` and ``ebaml.local.pair_completions``. Each pair term with a score adds a contribution
with the name of the term. A Lean proof covers the cell variables of the programs only
(``docs/pair-programs-proof.md``).
"""

import statistics
from collections.abc import Mapping

import attrs

from ebaml.core.custom_types import ExplainableBoostingModel, FeatureValue
from ebaml.core.exceptions import UnsupportedModelError
from ebaml.graphs.model_structure import Pairwise
from ebaml.local.counterfactuals import Totals
from ebaml.local.fact_features import read_main_effects
from ebaml.local.fact_types import Contribution, LocalFacts, LocalOptions, Prediction
from ebaml.local.local_kinds import LocalKind
from ebaml.local.pair_completions import reveal_pair_order, sample_pair_completions
from ebaml.local.pair_counterfactuals import choose_pair_counterfactuals
from ebaml.local.pair_model import PairwiseModel, read_pairwise
from ebaml.local.pair_reasons import find_pair_reason
from ebaml.local.pair_search import pair_search
from ebaml.local.sufficient_reasons import search_reasons


def _contributions(model: PairwiseModel, column: int) -> list[Contribution]:
    """List the effect of each main effect and each pair term on the score of the decision, largest first.

    Returns
    -------
    list[Contribution]
        One entry for each feature and each pair term with a score.

    """
    instance = model.instance
    contributions = [
        Contribution(
            feature.name,
            feature.label,
            float(feature.outputs(feature.bin_index)[column]),
            float(feature.output_stds(feature.bin_index)[column]),
        )
        for feature in model.features
    ]
    for table in model.tables:
        cell = table.cell(instance)
        first, second = model.features[table.first], model.features[table.second]
        contributions.append(
            Contribution(
                table.name,
                f"{first.name}={first.label}, {second.name}={second.label}",
                float(table.scores[cell.row, cell.column, column]),
                float(table.stds[cell.row, cell.column, column]),
            ),
        )
    return sorted(contributions, key=lambda contribution: abs(contribution.score), reverse=True)


def compute_pair_facts(
    ebm: ExplainableBoostingModel,
    structure: Pairwise,
    instance: Mapping[str, FeatureValue],
    kind: LocalKind,
    options: LocalOptions,
) -> LocalFacts:
    """Compute the three local explanations of one prediction of a model with pair terms.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The fitted EBM, a classifier or a regressor with pair terms.
    structure: Pairwise
        The structure of the model.
    instance: Mapping[str, FeatureValue]
        The value of every feature, by feature name.
    kind: LocalKind
        The kind of the model.
    options: LocalOptions
        The options. ``search`` must be a ``MipCover``, because a pair term has no exact algorithm without a solver.

    Returns
    -------
    LocalFacts
        The prediction, the contributions and the three explanations.

    Raises
    ------
    UnsupportedModelError
        If the options ask for a plan that the outer bags accept.

    """
    if options.recourse.accepted_by_bags:
        msg = "accepted_by_bags needs a model with no pair term. Fit the EBM with interactions=0, or omit the option."
        raise UnsupportedModelError(msg)
    deviation_weight = statistics.NormalDist().inv_cdf((1 + options.confidence_level) / 2)
    features = options.recourse.restrict(read_main_effects(ebm, instance, options.min_support))
    model = read_pairwise(ebm, structure, features)
    current = model.output_scores(model.instance)
    frame = kind.frame(
        current.scores,
        current.stds,
        intercepts=model.intercepts,
        confidence_level=options.confidence_level,
        decision=options.decision,
    )
    margins = frame.side.margins
    binding = frame.side.binding(current.scores)
    totals = Totals(current.scores, model.intercepts, deviation_weight)
    search = pair_search(options.search, options.seed)
    terms = [model.terms(margin.offset(model.intercepts), margin.sign, margin.columns) for margin in margins]
    order = reveal_pair_order(model, terms, search, deviation_weight)
    reasons = search_reasons(
        lambda weight: find_pair_reason(model, margins, attrs.evolve(totals, deviation_weight=weight), options),
        deviation_weight,
    )
    return LocalFacts(
        prediction=Prediction(
            decision=frame.side.label,
            output=frame.output,
            lower=frame.lower,
            upper=frame.upper,
            score=current.scores[frame.column],
            score_std=current.stds[frame.column],
            margin=binding.value(current.scores),
            threshold=binding.limit(current.scores),
            output_kind=kind.output_kind,
        ),
        contributions=_contributions(model, frame.column),
        counterfactuals=choose_pair_counterfactuals(model, frame, totals, kind=kind, options=options),
        sufficient_reason=reasons.robust,
        completions=sample_pair_completions(model, order, margins, totals, options),
        confidence_level=options.confidence_level,
        min_support=options.min_support,
        n_samples=options.n_samples,
        recourse=options.recourse,
        zero_pair_terms=list(structure.zero_pair_terms),
        fitted_sufficient_reason=reasons.fitted,
    )
