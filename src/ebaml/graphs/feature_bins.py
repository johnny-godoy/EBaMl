"""The bins of a feature in a term: intervals for a continuous feature, categories for a nominal one.

``interpret`` keeps several levels of cuts for a continuous feature in ``bins_``. A term of ``n`` features reads level
``n`` (counted from 1), or the last level when the feature has fewer. So the main effect and a pair term of one feature
can have different bins. A nominal feature has one level: a dict from each category to its position.
"""

from typing import cast

from interpret.glassbox._ebm._utils import convert_to_intervals  # ruff: ignore[import-private-name] -- interpret has no public convert_to_intervals

from ebaml.core.custom_types import BinRange, ExplainableBoostingModel, FeatureType, normalize_feature_type
from ebaml.core.exceptions import InvalidOptionError


def feature_bins(
    ebm: ExplainableBoostingModel,
    feature_index: int,
    *,
    term_size: int,
    use_feature_bounds: bool,
) -> list[BinRange] | list[str]:
    """Read the bins of a feature in a term of the EBM, without the missing and the unseen bin.

    Parameters
    ----------
    ebm: ExplainableBoostingModel
        The fitted EBM.
    feature_index: int
        The index of the feature in ``feature_names_in_``.
    term_size: int
        The number of features of the term: 1 for a main effect, 2 for a pair term.
    use_feature_bounds: bool
        If True, the first and the last interval of a continuous feature end at the minimum and the maximum of the
        feature that the EBM stores. If False, they end at -inf and inf.

    Returns
    -------
    list[BinRange] | list[str]
        The interval of each bin of a continuous feature, or the category of each bin of a nominal one, in the order
        of the scores.

    Raises
    ------
    InvalidOptionError
        If the feature type is not continuous or nominal.

    """
    feature_type = normalize_feature_type(ebm.feature_types_in_[feature_index])
    levels = ebm.bins_[feature_index]
    level = levels[min(term_size, len(levels)) - 1]
    match feature_type:
        case FeatureType.CONTINUOUS:
            intervals = convert_to_intervals(level)
            # feature bounds apply to continuous features only
            if use_feature_bounds:
                intervals[0] = (ebm.feature_bounds_[feature_index][0], intervals[0][1])
                intervals[-1] = (intervals[-1][0], ebm.feature_bounds_[feature_index][1])
            return intervals
        case FeatureType.NOMINAL:
            # the bins map each category to its (1-based, after the missing bin) position
            # interpret types bins_ as arrays, but the bins of a nominal feature are a dict of category to position
            positions = {position - 1: category for category, position in cast(dict[str, int], level).items()}
            # nosemgrep: ebaml-no-range-len -- positions is a dict, so the indexes look up its keys in order
            return [positions[bin_index] for bin_index in range(len(positions))]
        case _:
            raise InvalidOptionError(feature_type, [FeatureType.CONTINUOUS, FeatureType.NOMINAL])
