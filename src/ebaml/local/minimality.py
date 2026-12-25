"""The strength of the claim that a set of changes or of inputs is the smallest one.

A counterfactual and a sufficient reason are sets, and the facts say how far the set is proved to be the smallest.
``MinimalityStatus`` names the reason, so that a result never claims more than its search established (contract 2 of
``.claude/rules/semantic-contracts.md``). The prompts read only ``MinimalityStatus.is_optimal``, because the reader of
an explanation needs to know whether the set is optimal, and not how the code proved it. With costs, optimal means the
cheapest plan (``proofs/papers/recourse/paper.typ``).
"""

import enum


class MinimalityStatus(enum.StrEnum):
    """Why a set is, or is not, known to be the smallest.

    Members
    -------
    SORTING_PROOF
        A decision with one margin. Sorting the features finds the smallest set, as the proof paper shows.
    SOLVER_PROOF
        A covering problem. The solver proved that no smaller set is sufficient. The proof rests on the certificate of
        the solver, which Lean does not check.
    AT_LOWER_BOUND
        A covering problem. The set has as many members as the lower bound of the problem, so no smaller set exists.
        The bound rests on the LP solver, as the paper says.
    WITHIN_EXTRA_COST
        A covering problem with costs. The solver proved that the plan costs at most ``MipCover.extra_cost`` more than a
        cheapest plan, as a share of the cost of that plan. A cheaper plan may exist.
    UNPROVED
        A covering problem. The search found a set, but it did not prove that the set is the smallest. A smaller set may
        exist.
    FLOAT_NEAR_TIE
        A sum that the search tested is too close to its threshold for the floating-point arithmetic to decide its
        side. For a decision with one margin, the sum is a prefix of the sorted features. For a covering problem, it
        is a margin of the set that the solver returned. The set is the answer of the code, but no proof shows that it
        is the smallest.
    INPUT_OUTSIDE_PROVED_RANGE
        A score, a deviation, an offset or a gain is larger than ``2^900`` in size, which is outside the range that the
        proofs cover. Only ``EBAML_UNPROVEN_INPUTS=warn`` allows such a run. The set is the answer of the code, but no
        proof shows that it is sufficient or the smallest. This status takes precedence over ``FLOAT_NEAR_TIE``,
        because the error bound of the near-tie check also needs the proved range.
    """

    SORTING_PROOF = "sorting_proof"
    SOLVER_PROOF = "solver_proof"
    AT_LOWER_BOUND = "at_lower_bound"
    WITHIN_EXTRA_COST = "within_extra_cost"
    UNPROVED = "unproved"
    FLOAT_NEAR_TIE = "float_near_tie"
    INPUT_OUTSIDE_PROVED_RANGE = "input_outside_proved_range"

    @classmethod
    def of_kernel(cls, *, certified: bool, in_proved_range: bool, proved: "MinimalityStatus") -> "MinimalityStatus":
        """Choose the status of a set from the two flags of the kernel that checked it.

        Parameters
        ----------
        certified: bool
            The kernel certified each sign that it tested.
        in_proved_range: bool
            Every input of the kernel is inside the proved range.
        proved: MinimalityStatus
            The status of the set when both flags are true.

        Returns
        -------
        MinimalityStatus
            ``INPUT_OUTSIDE_PROVED_RANGE`` if an input is outside the proved range, else ``FLOAT_NEAR_TIE`` if the
            kernel did not certify a sign, else ``proved``.

        Examples
        --------
        >>> proved = MinimalityStatus.SORTING_PROOF
        >>> str(MinimalityStatus.of_kernel(certified=False, in_proved_range=False, proved=proved))
        'input_outside_proved_range'

        """
        if not in_proved_range:
            return cls.INPUT_OUTSIDE_PROVED_RANGE
        return proved if certified else cls.FLOAT_NEAR_TIE

    @property
    def is_optimal(self) -> bool:
        """Tell whether the set is optimal: no smaller set exists, or no cheaper plan when the changes have costs.

        Returns
        -------
        bool
            False for ``WITHIN_EXTRA_COST``, ``UNPROVED``, ``FLOAT_NEAR_TIE`` and ``INPUT_OUTSIDE_PROVED_RANGE``.

        """
        return self not in {
            MinimalityStatus.WITHIN_EXTRA_COST,
            MinimalityStatus.UNPROVED,
            MinimalityStatus.FLOAT_NEAR_TIE,
            MinimalityStatus.INPUT_OUTSIDE_PROVED_RANGE,
        }
