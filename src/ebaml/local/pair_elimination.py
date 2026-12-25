"""The lowest value of a sum over pairs of features, found by the elimination of one feature after another.

The margin of a model with pair terms is a sum of one number for each feature and one number for each pair term. Few
features share a pair term, so the lowest margin needs no solver. The elimination takes one feature, finds its best
choice for each choice of the features that share a term with it, and puts the result in place of the feature. This is
the elimination of variables of dynamic programming (Bertelè and Brioschi, 1972).

The size of the largest table grows with the number of features that one step couples. ``PairSum.fits`` tells whether
every table stays below ``LARGEST_TABLE``. If it does not, the caller asks the solver. The unit tests compare each
result with an enumeration of every assignment. No Lean theorem covers this module.
"""

import math
from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

# The most entries of a table that one step builds: 16 MB of floats.
LARGEST_TABLE = 2_000_000


@attrs.frozen
class PairNumbers:
    """The numbers of one pair term: one row for each choice of the first feature, one column for each of the second."""

    first: int
    second: int
    values: npt.NDArray[np.float64]

    def beside(self, feature: int, selection: Sequence[int]) -> npt.NDArray[np.float64]:
        """Read the numbers of each choice of a feature of the term, while the other feature keeps its choice.

        Parameters
        ----------
        feature: int
            The first or the second feature of the term.
        selection: Sequence[int]
            The choice of each feature.

        Returns
        -------
        npt.NDArray[np.float64]
            One number for each choice of the feature.

        """
        return self.values[:, selection[self.second]] if feature == self.first else self.values[selection[self.first]]


@attrs.frozen
class _Target:
    """A feature to eliminate, and the features of the table of its step: itself and those that share a table with it.

    The features go up. ``rest`` leaves out the feature itself.
    """

    feature: int
    scope: tuple[int, ...]

    @property
    def rest(self) -> tuple[int, ...]:
        """The features that the best choice of the feature depends on."""
        return tuple(member for member in self.scope if member != self.feature)


@attrs.frozen
class _Step:
    """An eliminated feature.

    ``table`` has the lowest sum of the parts that the elimination has read so far, for each choice of the scope, and
    ``lowest`` has its minimum over the choices of the feature, for each choice of the rest.
    """

    target: _Target
    table: npt.NDArray[np.float64]
    lowest: npt.NDArray[np.float64]


def _spread(
    values: npt.NDArray[np.float64],
    scope: Sequence[int],
    larger: Sequence[int],
) -> npt.NDArray[np.float64]:
    """Give a table an axis of length 1 for each feature of a larger scope that it lacks.

    Returns
    -------
    npt.NDArray[np.float64]
        The table, ready to add to a table of the larger scope.

    """
    sizes = dict(zip(scope, values.shape, strict=True))
    return values.reshape([sizes.get(feature, 1) for feature in larger])


def _lowest_over(
    values: npt.NDArray[np.float64],
    scope: Sequence[int],
    smaller: Sequence[int],
) -> npt.NDArray[np.float64]:
    """Take the minimum of a table over each feature that a smaller scope lacks.

    Returns
    -------
    npt.NDArray[np.float64]
        The table of the smaller scope. numpy gives a number for an empty scope, and the function makes it an array.

    """
    return np.asarray(values.min(axis=tuple(axis for axis, feature in enumerate(scope) if feature not in smaller)))


@attrs.frozen
class PairSum:
    """A sum over an assignment of one choice to each feature.

    Attributes
    ----------
    offset: float
        The part of the sum that no choice changes.
    singles: list[npt.NDArray[np.float64]]
        For each feature, the number of each of its choices.
    pairs: list[PairNumbers]
        The numbers of the pair terms.

    Examples
    --------
    The pair term rewards two features that both take their second choice:

    >>> term = PairNumbers(0, 1, np.array([[0.0, 0.0], [0.0, -5.0]]))
    >>> PairSum(1.0, [np.array([0.0, 1.0]), np.array([0.0, 2.0])], [term]).lowest()
    [1, 1]

    """

    offset: float
    singles: list[npt.NDArray[np.float64]]
    pairs: list[PairNumbers]

    @property
    def scale(self) -> float:
        """The size of the largest number of the sum, at least 1."""
        numbers = [*self.singles, *(pair.values for pair in self.pairs)]
        return max([1.0, abs(self.offset), *(float(np.abs(values).max()) for values in numbers)])

    def total(self, selection: Sequence[int]) -> float:
        """Add up the sum of an assignment.

        Parameters
        ----------
        selection: Sequence[int]
            The choice of each feature.

        Returns
        -------
        float
            The sum.

        """
        singles = sum(float(values[choice]) for values, choice in zip(self.singles, selection, strict=True))
        pairs = sum(float(pair.values[selection[pair.first], selection[pair.second]]) for pair in self.pairs)
        return self.offset + singles + pairs

    def moves(self, selection: Sequence[int], feature: int) -> npt.NDArray[np.float64]:
        """Find how much the sum changes when one feature takes another choice.

        Parameters
        ----------
        selection: Sequence[int]
            The choice of each feature.
        feature: int
            The feature that moves.

        Returns
        -------
        npt.NDArray[np.float64]
            For each choice of the feature, the new sum minus the sum of ``selection``.

        """
        numbers = self.singles[feature] + sum(
            pair.beside(feature, selection) for pair in self.pairs if feature in {pair.first, pair.second}
        )
        moved: npt.NDArray[np.float64] = numbers - numbers[selection[feature]]
        return moved

    def scaled(self, factor: float, extra: float = 0.0) -> "PairSum":
        """Multiply every number by a factor, and add a constant to the sum.

        Parameters
        ----------
        factor: float
            The factor.
        extra: float
            The constant.

        Returns
        -------
        PairSum
            The new sum.

        """
        return PairSum(
            factor * self.offset + extra,
            [factor * values for values in self.singles],
            [PairNumbers(pair.first, pair.second, factor * pair.values) for pair in self.pairs],
        )

    def with_costs(self, costs: Sequence[npt.NDArray[np.float64]]) -> "PairSum":
        """Add a cost to each choice of each feature.

        Parameters
        ----------
        costs: Sequence[npt.NDArray[np.float64]]
            For each feature, the cost of each of its choices.

        Returns
        -------
        PairSum
            The new sum.

        """
        singles = [cost + values for cost, values in zip(costs, self.singles, strict=True)]
        return PairSum(self.offset, singles, self.pairs)

    def restricted(self, kept: Sequence[npt.NDArray[np.intp]]) -> "PairSum":
        """Leave out choices.

        Parameters
        ----------
        kept: Sequence[npt.NDArray[np.intp]]
            For each feature, the positions of the choices that stay.

        Returns
        -------
        PairSum
            The sum. Its choices are the positions in ``kept``.

        """
        return PairSum(
            self.offset,
            [values[positions] for values, positions in zip(self.singles, kept, strict=True)],
            [
                PairNumbers(pair.first, pair.second, pair.values[kept[pair.first]][:, kept[pair.second]])
                for pair in self.pairs
            ],
        )

    def fits(self) -> bool:
        """Tell whether the elimination needs no table above ``LARGEST_TABLE``.

        Returns
        -------
        bool
            Whether the tables are small enough. The numbers of the sum do not matter, only its choices and its pairs.

        """
        return all(self._size(target.scope) <= LARGEST_TABLE for target in self._order())

    def lowest(self) -> list[int]:
        """Find an assignment with the lowest sum. Check ``fits`` first, because the tables can be large.

        Returns
        -------
        list[int]
            The choice of each feature.

        """
        selection = [0 for _ in self.singles]
        # the last feature that goes depends on no other one, so the steps give their choices in the reverse order
        for step in reversed(self._eliminate()):
            scope = step.target.scope
            line = tuple(slice(None) if member == step.target.feature else selection[member] for member in scope)
            selection[step.target.feature] = int(step.table[line].argmin())
        return selection

    def lowest_with_each(self) -> list[npt.NDArray[np.float64]]:
        """Find, for each choice of each feature, the lowest sum of the assignments with that choice.

        The steps go back in the reverse order. The table of a step lacks the parts that a later step reads, and the
        lowest sums of that later step add them. Check ``fits`` first, because the tables can be large.

        Returns
        -------
        list[npt.NDArray[np.float64]]
            For each feature, one sum for each choice.

        """
        steps = self._eliminate()
        total = np.asarray(self.offset + sum(float(step.lowest) for step in steps if not step.target.rest))
        # for each feature, the lowest sum of the whole for each choice of the scope of its step
        whole: dict[int, npt.NDArray[np.float64]] = {}
        scopes: dict[int, tuple[int, ...]] = {}
        for step in reversed(steps):
            scope, rest = step.target.scope, step.target.rest
            # the features go into both mappings in the reverse order, so the last one in the rest is the next step
            following = next((feature for feature in reversed(scopes) if feature in rest), None)
            outside = total if following is None else _lowest_over(whole[following], scopes[following], rest)
            whole[step.target.feature] = step.table + _spread(np.asarray(outside - step.lowest), rest, scope)
            scopes[step.target.feature] = scope
        return [_lowest_over(whole[feature], scopes[feature], (feature,)) for feature, _ in enumerate(self.singles)]

    def _size(self, scope: Sequence[int]) -> int:
        return math.prod(len(self.singles[feature]) for feature in scope)

    def _order(self) -> list[_Target]:
        """Choose the order of the elimination: the feature with the smallest table first.

        Returns
        -------
        list[_Target]
            Every feature, with the scope of its table.

        """
        neighbors: dict[int, set[int]] = {feature: set() for feature, _ in enumerate(self.singles)}
        for pair in self.pairs:
            neighbors[pair.first].add(pair.second)
            neighbors[pair.second].add(pair.first)
        order = []
        while neighbors:
            feature = min(neighbors, key=lambda candidate: self._size([candidate, *neighbors[candidate]]))
            coupled = neighbors.pop(feature)
            # the step puts one table over all of its neighbors, so each of them now depends on the others
            for member in coupled:
                neighbors[member] = (neighbors[member] | coupled) - {feature, member}
            order.append(_Target(feature, tuple(sorted({feature, *coupled}))))
        return order

    def _eliminate(self) -> list[_Step]:
        """Eliminate one feature after another.

        Returns
        -------
        list[_Step]
            The steps, in their order.

        """
        # each table with its scope, which goes up
        tables: list[tuple[tuple[int, ...], npt.NDArray[np.float64]]] = [
            ((feature,), values) for feature, values in enumerate(self.singles)
        ]
        for pair in self.pairs:
            in_order = pair.first < pair.second
            scope = (pair.first, pair.second) if in_order else (pair.second, pair.first)
            tables.append((scope, pair.values if in_order else pair.values.T))
        steps = []
        for target in self._order():
            joint = np.zeros([len(self.singles[member]) for member in target.scope])
            for scope, values in tables:
                if target.feature in scope:
                    joint += _spread(values, scope, target.scope)
            step = _Step(target, joint, _lowest_over(joint, target.scope, target.rest))
            tables = [(scope, values) for scope, values in tables if target.feature not in scope]
            tables.append((target.rest, step.lowest))
            steps.append(step)
        return steps
