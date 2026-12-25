"""Register the tools of the MCP server that read predictions: one explained in full, or a group of rows counted."""

from collections.abc import Mapping, Sequence

import attrs
from mcp.server.mcpserver import MCPServer

from ebaml.core.custom_types import FeatureValue
from ebaml.mcp import explain_tools, row_tools
from ebaml.mcp.model_store import ModelStore
from ebaml.mcp.tool_replies import json_reply, tool_errors


def register_prediction_tools(server: MCPServer, store: ModelStore, min_support: float = 0.01) -> None:
    """Register the tool that explains one prediction and the tool that counts the predictions of a group.

    Parameters
    ----------
    server: MCPServer
        The server to add them to.
    store: ModelStore
        The session.
    min_support: float, default=0.01
        The default of the argument ``min_support`` of ``explain_prediction``. See ``LocalOptions.min_support``.

    """
    _register_explain_tool(server, store, min_support)
    _register_row_tool(server, store)


def _register_explain_tool(server: MCPServer, store: ModelStore, default_support: float) -> None:
    """Register the tool that explains one prediction.

    Parameters
    ----------
    server: MCPServer
        The server to add it to.
    store: ModelStore
        The session.
    default_support: float
        The support that a value needs when the agent gives no ``min_support``.

    """

    @server.tool()
    def explain_prediction(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] -- an MCP tool takes its arguments as named JSON fields
        instance: Mapping[str, FeatureValue] | None = None,
        row: int | None = None,
        confidence_level: float = 0.95,
        min_support: float = default_support,
        revision: str = "current",
        immutable: Sequence[str] = (),
        allowed: Mapping[str, explain_tools.AllowedValuesArgument] | None = None,
        missing_codes: Mapping[str, Sequence[float | str]] | None = None,
        difficulty: Mapping[str, float] | None = None,
        cost_strategy: explain_tools.CostStrategyName = explain_tools.CostStrategyName.UNIT,
        difficulty_from_model: bool = False,  # ruff: ignore[boolean-annotated-positional-parameter, boolean-positional-parameter-default] -- an MCP tool takes a JSON boolean by name
        max_changes: int | None = None,
        plans: int = 1,
        accepted_by_bags: bool = False,  # ruff: ignore[boolean-annotated-positional-parameter, boolean-positional-parameter-default] -- an MCP tool takes a JSON boolean by name
    ) -> str:
        """Explain one prediction of a classifier or a regressor with exact facts.

        A regressor's explanation keeps the answer to the question "is the predicted value above the average
        prediction?". Give the value of every feature in instance, or give the number of a row of the data that the
        server loaded. The explanation uses the model at revision, which is the current model with all edits by
        default.

        The facts cover the realistic values of the other features: a value needs a share of min_support of the
        training data. The person who started the server chose the default of min_support, so leave the argument out.
        Pass min_support 0 only if the person asks about rare or extreme values. If rare_values_left_out is true, say
        that the sufficient reason holds for the realistic values of the others, because a rare value can break it.

        The counterfactual is a plan that the person can carry out. immutable names the features that it must not
        change. allowed gives the values that some features may take: {"levels": [...]} for a category, or {"low",
        "high", "match": "overlap" | "inside"} for a number. missing_codes gives the values that mean "no record", such
        as {"months_since_inquiry": [-9, -8]}, so that no plan moves a feature to them. difficulty multiplies the cost
        of the changes of some features (2 is twice as hard) on top of cost_strategy: "unit" (every change costs 1) or
        "data" (the distance in the training data). Set difficulty_from_model when propose_difficulties gave the
        difficulty, so that the texts call it a guess. max_changes caps the changes of a plan, and plans asks for
        several diverse plans. Set accepted_by_bags when the plan must outlive a new fit of the model: each outer bag of
        the EBM must then accept it. That is an estimate, not a guarantee, and it needs a model with no pair term.

        Returns
        -------
        str
            JSON with the session (the revision that the call read), the facts and their texts. The facts have the
            plans (``counterfactuals``, cheapest first, each with its cost and its ``minimality``), the sufficient
            reason (the features that fix the prediction) and the share of completions with the same prediction. A
            sufficient reason of null means that no set fixes the prediction at confidence_level. The
            ``fitted_sufficient_reason`` then has the set of the model as fitted, which the uncertainty of the model can
            break. Give both answers, and name the confidence of each. A share of completions is an estimate from a
            sample, so even a share of 1 is no guarantee: only a sufficient reason fixes the prediction.

        """
        with tool_errors():
            arguments = explain_tools.RecourseArguments(
                immutable=immutable,
                allowed=allowed or {},
                missing_codes=missing_codes or {},
                difficulty=difficulty or {},
                cost_strategy=cost_strategy,
                difficulty_from_model=difficulty_from_model,
                max_changes=max_changes,
                plans=plans,
                accepted_by_bags=accepted_by_bags,
            )
            request = explain_tools.PredictionRequest(
                instance=instance,
                row=row,
                confidence_level=confidence_level,
                min_support=min_support,
                revision=revision,
                recourse=explain_tools.recourse_options(arguments),
            )
            explanation = explain_tools.explain_prediction(store, request)
            return json_reply(attrs.asdict(explanation))


def _register_row_tool(server: MCPServer, store: ModelStore) -> None:
    @server.tool()
    def get_row_counts(conditions: Sequence[row_tools.RowConditionArgument] = (), revision: str = "current") -> str:
        """Count the rows of the data that meet every condition, with the predictions of the model for them.

        Use it for a question about a group of rows, such as "how many people over 40 does the model reject?". Each
        condition is {"feature", "operator", "value"}, for example {"feature": "age", "operator": "greater_than",
        "value": 40}. With no condition, the result covers every row. To compare two groups, call the tool twice.

        Returns
        -------
        str
            JSON with the session, the group and a note. The group has the number of rows, the first row numbers (for
            explain_prediction), the count and the mean probability of each predicted class, or the mean value of a
            regressor. With --labels, it also has the metrics on the group and the first wrong rows.

        """
        with tool_errors():
            return json_reply(attrs.asdict(row_tools.get_row_counts(store, conditions, revision)))
