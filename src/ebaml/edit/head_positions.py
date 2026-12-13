"""The position of the head of an edit session, with contracts that Nagini proves.

The head of a session is a position: the number of applied edits, from 0 for the original model to the number of
edits. Every move of the head (undo, redo, checkout) must keep this invariant, because the session reads the edit and
the model at ``position - 1``. The functions of this module compute each new position, and their contracts say that
the result keeps the invariant.

The comment lines that start with ``# @`` are the contracts, and one contract can run over several such lines.
Python skips them. ``scripts/verification/nagini.py`` turns each one into a statement of ``nagini_contracts`` and runs
Nagini on the result. Nagini proves each function against its contracts, and proves that each loop ends. The module
uses the Python subset that Nagini reads: plain integers, lists and loops with an index.
"""


def stepped_position(position: int, edit_count: int, step: int) -> int | None:
    """Find the position that is ``step`` edits after the head, or ``None`` if the history ends before it.

    Parameters
    ----------
    position: int
        The position of the head, from 0 to ``edit_count``.
    edit_count: int
        The number of edits of the session.
    step: int
        The number of edits to move: -1 for an undo, 1 for a redo.

    Returns
    -------
    int | None
        ``position + step`` if it is from 0 to ``edit_count``, else ``None``.

    Examples
    --------
    >>> stepped_position(2, 3, -1)
    1
    >>> stepped_position(0, 3, -1) is None
    True

    """
    # @ Requires(0 <= position and position <= edit_count)
    # @ Ensures(Implies(Result() is not None, Result() == position + step))
    # @ Ensures(Implies(Result() is not None, 0 <= Result() and Result() <= edit_count))
    # @ Ensures(Implies(Result() is None, position + step < 0 or position + step > edit_count))
    target = position + step
    if not 0 <= target <= edit_count:
        return None
    return target


# The parameter is a list and not a Sequence, because Nagini reads only the built-in list of its subset.
def revision_position(revision: str, edit_ids: list[str]) -> int | None:
    """Find the position of the head after the first edit with an id, or ``None`` if no edit has it.

    Parameters
    ----------
    revision: str
        The id of an edit.
    edit_ids: list[str]
        The id of each edit of the session, in the order of the history.

    Returns
    -------
    int | None
        One more than the index of the first edit with the id, from 1 to the number of edits. ``None`` if no edit has
        the id.

    Examples
    --------
    >>> revision_position("b", ["a", "b", "b"])
    2
    >>> revision_position("c", ["a", "b"]) is None
    True

    """
    # @ Requires(Acc(list_pred(edit_ids), 1 / 2))
    # @ Ensures(Acc(list_pred(edit_ids), 1 / 2))
    # @ Ensures(Implies(Result() is not None, 1 <= Result() and Result() <= len(edit_ids)))
    # @ Ensures(Implies(Result() is not None, edit_ids[Result() - 1] == revision))
    # @ Ensures(Implies(Result() is not None, Forall(int, lambda earlier: Implies(
    # @     0 <= earlier and earlier < Result() - 1, edit_ids[earlier] != revision))))
    # @ Ensures(Implies(Result() is None, Forall(int, lambda index: Implies(
    # @     0 <= index and index < len(edit_ids), edit_ids[index] != revision))))
    index = 0
    while index < len(edit_ids):
        # @ Invariant(Acc(list_pred(edit_ids), 1 / 4))
        # @ Invariant(0 <= index and index <= len(edit_ids))
        # @ Invariant(Forall(int, lambda earlier: Implies(
        # @     0 <= earlier and earlier < index, edit_ids[earlier] != revision)))
        # @ Invariant(MustTerminate(len(edit_ids) - index))
        if edit_ids[index] == revision:
            return index + 1
        index += 1
    return None
