"""The tool that counts the rows of ``--data`` that meet some conditions. It calls no LLM.

An agent gives the conditions as data (a feature, an operator and a value), never as code or as a query text.
"""

from collections.abc import Sequence
from typing import TypedDict

import attrs

from ebaml.edit.edit_session import CURRENT, RevisionInfo
from ebaml.edit.row_conditions import RowCondition, RowOperator
from ebaml.edit.row_groups import RowGroup, describe_rows
from ebaml.mcp.model_store import ModelStore

_NO_LABELS = (
    "The server has no label column (--labels), so the result has no accuracy and no wrong rows. Tell the person that"
    " nobody can say from this result how often the model is right."
)


class RowConditionArgument(TypedDict):
    """One condition on a row, as a tool takes it.

    ``operator`` compares the value of the row in the column ``feature`` with ``value``. A column of texts takes
    ``equals`` and ``not_equals`` only.
    """

    feature: str
    operator: RowOperator
    value: str | bool | float


@attrs.frozen
class RowCount:
    """The rows that meet the conditions, and the state of the session.

    ``note`` says what the result leaves out when the server has no label column.
    """

    session: RevisionInfo
    group: RowGroup
    note: str | None


def get_row_counts(
    store: ModelStore,
    conditions: Sequence[RowConditionArgument] = (),
    revision: str = CURRENT,
) -> RowCount:
    """Count the rows of ``--data`` that meet every condition, with the predictions of the model for them.

    Parameters
    ----------
    store: ModelStore
        The session.
    conditions: Sequence[RowConditionArgument]
        The conditions. With none, the result covers every row.
    revision: str, default="current"
        The revision whose predictions to count.

    Returns
    -------
    RowCount
        The counts. Without ``--data``, the call raises an ``InvalidInstanceError``.

    """
    data = store.rows()
    read = store.read(revision)
    labels = store.labels()
    group = describe_rows(
        read.model,
        data,
        [RowCondition(condition["feature"], condition["operator"], condition["value"]) for condition in conditions],
        labels=labels,
    )
    return RowCount(read.info, group, _NO_LABELS if labels is None else None)
