"""Create the MCP server, register the tools and start it from the command line.

Each tool is a thin adapter. It calls a function of a lower layer and turns the result into JSON text. A package error
(``EBaMlError``) becomes a tool error with its message.
"""

import asyncio
import contextlib
import sys
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Annotated

import attrs
import cyclopts
import structlog
from mcp.server.mcpserver import Context, Elicit, Image, MCPServer, Resolve
from mcp.server.mcpserver.exceptions import ToolError

from ebaml.core.custom_types import FeatureValue, GraphMode, JSONValue, Normalization, Transport, VisionFallback
from ebaml.core.exceptions import EBaMlError
from ebaml.core.json_codec import to_json
from ebaml.edit.constraints import DEFAULT_TOLERANCE
from ebaml.edit.edit_session import EditSession
from ebaml.llm.options import GraphOptions, ModelOptions
from ebaml.mcp import bin_lists, edit_tools, effect_tools, explain_tools, llm_tools, read_tools, save_tools
from ebaml.mcp.model_store import ModelStore, load_data, load_model

_INSTRUCTIONS = (
    "This server gives you a fitted Explainable Boosting Machine (EBM), a model that is a sum of one graph per feature."
    " Start with get_model_summary and list_features. Read a graph with get_graph, or look at it with"
    " get_graph_image if you read images. Explain one prediction with"
    " explain_prediction. Every result of these tools is exact and comes from the model, not from a language model."
    " When the person wants a plan to change a prediction, ask which features they cannot change and which changes"
    " are hard, and pass them to explain_prediction as immutable, allowed and difficulty."
    " You can also edit the model so that it meets a business requirement of the person. An edit changes real"
    " predictions, so apply only what the person asked for. Work in this order: read the graph with get_graph and"
    " list_bins, call preview_edit, read the report and the effect on the data, call apply_edit with the reason, and"
    " tell the person what changed. If the person states business constraints, call check_constraints first: each"
    " violation comes with an edit that repairs it. The server edits a copy and never changes the model file. If the"
    " server has save_model, call it only when the person wants the edited model saved."
)
_EDIT_WORKFLOW = (
    "Working order: read the graph (get_graph, list_bins), call preview_edit, read the report and the effect on the"
    " data, call apply_edit with the reason, and tell the person what changed. An edit changes real predictions, so"
    " apply only what the person asked for. If several edits meet the requirement, propose the one that changes the"
    " fewest scores. A direct edit does not re-centre the graph: the report shows the shift of the weighted mean of"
    " the graph, and the edit Recenter moves that mean into the intercept with no change of any prediction."
    " A multiclass model has one score per class in each bin, so its edits take class_label: the class to change, or"
    " null for every class. Only the differences between the classes change a probability: an edit of one class"
    " also changes the probabilities of the other classes, and the same shift of every class changes none."
    " An edit of a feature changes its main effect only, and the report names the pair terms that still use the"
    " feature. To change a pair term, use ShiftCells, SetCells, ScalePairTerm, ZeroPairTerm or PurifyPairTerm, and read"
    " the bins of its rows and columns with list_bins(term). PurifyPairTerm moves the means of the term into the main"
    " effects and changes no prediction."
)

_CONSTRAINT_WORKFLOW = (
    "Find the business constraints that the model breaks. The check reads the model and changes nothing. Each"
    " violation names the bins that break the constraint, the largest excess, and the repair: an edit object that"
    " preview_edit and apply_edit take as it is. Preview a repair and read its effect on the data before you apply"
    " it, because a repair changes real predictions. A repair of one constraint can break another one, so call"
    " check_constraints again after each repair. A constraint other than Unused reads the main effect of the feature"
    " only, and a pair term can still change the effect of the feature. A difference at or below the tolerance is not"
    " a violation. For a multiclass model, class_label names the class that must meet the constraint, or null for"
    " every class."
)


def _json(value: JSONValue) -> str:
    """Write a value as JSON text.

    Returns
    -------
    str
        The text.

    """
    return to_json(value, indent=True).decode()


@contextlib.contextmanager
def _tool_errors() -> Generator[None]:
    """Turn a package error into a tool error with its message. Other errors pass on.

    Raises
    ------
    ToolError
        If the body raises an ``EBaMlError``.

    """
    try:
        yield
    except EBaMlError as error:
        raise ToolError(str(error)) from error


def create_server(
    store: ModelStore,
    llm: ModelOptions | None = None,
) -> MCPServer:
    """Create the server and register the tools.

    Parameters
    ----------
    store: ModelStore
        The session.
    llm: ModelOptions, optional
        The LLM. Without it, the server has no LLM tools.

    Returns
    -------
    MCPServer
        The server.

    """
    server = MCPServer("ebaml", instructions=_INSTRUCTIONS)
    _register_read_tools(server, store)
    _register_image_tool(server, store)
    _register_explain_tools(server, store)
    _register_bin_tools(server, store)
    _register_constraint_tool(server, store)
    _register_effect_tools(server, store)
    _register_history_tools(server, store)
    if store.output_directory is not None:
        _register_save_tool(server, store)
    if llm is not None:
        _register_llm_tools(server, store, llm)
    return server


def _register_read_tools(server: MCPServer, store: ModelStore) -> None:
    """Register the tools and the resource that read the model.

    Parameters
    ----------
    server: MCPServer
        The server to add them to.
    store: ModelStore
        The session.

    """

    @server.tool()
    def get_model_summary(revision: str = "current") -> str:
        """Summarize the model: its kind, outputs or classes, intercept, number of features and pair terms.

        Call this first. A pair term, such as ``"age & income"``, is the joint effect of two features, and the graph
        tools read it by that name. Give revision to read the model as it was at an earlier edit: ``original``,
        ``current`` or the id of a revision of list_edits. A read of a revision never changes the model.

        Returns
        -------
        str
            JSON with the kind, outputs, classes, score_meaning, intercept, feature_count, pair_terms, zero_pair_terms
            (the pair terms whose scores are all zero, which change no prediction) and session (the revision that the
            call read, the head, and how many edits the head holds).

        """
        with _tool_errors():
            return _json(attrs.asdict(read_tools.model_summary(store, revision)))

    @server.tool()
    def list_features(revision: str = "current") -> str:
        """List the features and the pair terms of the model with their importance, the most important first.

        Call this to choose the term to read with get_graph: a feature, or a pair term. Give revision to read an
        earlier edit of the model.

        Returns
        -------
        str
            JSON with the session (the revision that the call read, the head, and how many edits the head holds), the
            list of features, each with its name, type and importance, and the list of pair terms with a score, each
            with its name, its two features and its importance.

        """
        with _tool_errors():
            return _json(attrs.asdict(read_tools.list_features(store, revision)))

    @server.tool()
    def get_graph(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] -- one parameter for each option of the tool
        term: str,
        revision: str = "current",
        normalization: Normalization = Normalization.NONE,
        x_axis_precision: int | None = None,
        y_axis_precision: int | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Read the graph of one term: the score of the model for each value or interval.

        term is a feature name, or the name of a pair term such as ``"age & income"``: use list_features for the names.
        The graph of a feature is its main effect. The graph of a pair term is a table of scores, with the bins of one
        feature as rows and the bins of the other as columns, and it adds to the main effects. A high score raises the
        prediction. Lower max_tokens to get a shorter text: by default a feature gets 3000 tokens and a pair term
        16000. Give revision to read the graph as it was at an earlier edit, for example ``original`` to compare it
        with the current graph.

        Returns
        -------
        str
            A line with the revision, the number of edits that the head holds and the pair terms of a feature that its
            graph does not show, then the text of the graph.

        """
        with _tool_errors():
            return read_tools.graph_text(
                store,
                term,
                revision=revision,
                normalization=normalization,
                x_axis_precision=x_axis_precision,
                y_axis_precision=y_axis_precision,
                max_tokens=max_tokens,
            )

    @server.resource("ebm://graphs/{term}")
    def graph_resource(term: str) -> str:
        """Read the graph of one term, a feature or a pair term, as text, with the default options of get_graph.

        Returns
        -------
        str
            The text of the graph.

        """
        with _tool_errors():
            return read_tools.graph_text(store, term)


def _register_image_tool(server: MCPServer, store: ModelStore) -> None:
    """Register the tool that draws a graph as an image, for an agent that reads images.

    Parameters
    ----------
    server: MCPServer
        The server to add it to.
    store: ModelStore
        The session.

    """

    @server.tool()
    def get_graph_image(
        term: str,
        revision: str = "current",
        normalization: Normalization = Normalization.NONE,
    ) -> list[str | Image]:
        """Look at the graph of one term as a PNG image: the score of the model for each value or interval.

        term is a feature name, or the name of a pair term such as ``"age & income"``. Use it if you read images: the
        shape of a graph (a jump, a plateau, a trend) is quicker to see in a picture. Take exact numbers from
        get_graph, because a picture gives no exact value. For a feature, a band or error bars show the 95% confidence
        interval. A pair term is a heat map: blue for a negative score, white for zero and red for a positive score,
        with no confidence interval. Give revision to look at the graph as it was at an earlier edit.

        Returns
        -------
        list[str | Image]
            A note with the revision and the pair terms of a feature that the image leaves out, then the image.

        """
        with _tool_errors():
            picture = read_tools.graph_picture(store, term, revision=revision, normalization=normalization)
            return [picture.note, Image(data=picture.png, format="png")]


def _register_explain_tools(server: MCPServer, store: ModelStore) -> None:
    """Register the tool that explains one prediction.

    Parameters
    ----------
    server: MCPServer
        The server to add it to.
    store: ModelStore
        The session.

    """

    @server.tool()
    def explain_prediction(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] -- an MCP tool takes its arguments as named JSON fields
        instance: Mapping[str, FeatureValue] | None = None,
        row: int | None = None,
        confidence_level: float = 0.95,
        revision: str = "current",
        immutable: Sequence[str] = (),
        allowed: Mapping[str, explain_tools.AllowedValuesArgument] | None = None,
        difficulty: Mapping[str, float] | None = None,
        cost_strategy: explain_tools.CostStrategyName = explain_tools.CostStrategyName.UNIT,
        difficulty_from_model: bool = False,  # ruff: ignore[boolean-annotated-positional-parameter, boolean-positional-parameter-default] -- an MCP tool takes a JSON boolean by name
        max_changes: int | None = None,
        plans: int = 1,
    ) -> str:
        """Explain one prediction of a classifier or a regressor with exact facts.

        A regressor's explanation keeps the answer to the question "is the predicted value above the average
        prediction?". Give the value of every feature in instance, or give the number of a row of the data that the
        server loaded. The explanation uses the model at revision, which is the current model with all edits by
        default.

        The counterfactual is a plan that the person can carry out. immutable names the features that it must not
        change. allowed gives the values that some features may take: {"levels": [...]} for a category, or {"low",
        "high", "match": "overlap" | "inside"} for a number. difficulty multiplies the cost of the changes of some
        features (2 is twice as hard) on top of cost_strategy: "unit" (every change costs 1) or "data" (the distance
        in the training data). Set difficulty_from_model when propose_difficulties gave the difficulty, so that the
        texts call it a guess. max_changes caps the changes of a plan, and plans asks for several diverse plans.

        Returns
        -------
        str
            JSON with the session (the revision that the call read), the facts and their texts. The facts have the
            plans (``counterfactuals``, cheapest first, each with its cost and its ``minimality``), the sufficient
            reason (the features that fix the prediction) and the share of completions with the same prediction. A
            sufficient reason of null means that no set fixes the prediction at confidence_level. It does not mean that
            no set exists for the model as fitted: call the tool again with confidence_level 0 to ask for that one, and
            name the confidence of each answer. A share of completions is an estimate from a sample, so even a share of
            1 is no guarantee: only the sufficient reason names features that fix the prediction.

        """
        with _tool_errors():
            arguments = explain_tools.RecourseArguments(
                immutable=immutable,
                allowed=allowed or {},
                difficulty=difficulty or {},
                cost_strategy=cost_strategy,
                difficulty_from_model=difficulty_from_model,
                max_changes=max_changes,
                plans=plans,
            )
            request = explain_tools.PredictionRequest(
                instance=instance,
                row=row,
                confidence_level=confidence_level,
                revision=revision,
                recourse=explain_tools.recourse_options(arguments),
            )
            explanation = explain_tools.explain_prediction(store, request)
            return _json(attrs.asdict(explanation))


def _register_bin_tools(server: MCPServer, store: ModelStore) -> None:
    """Register the tools that list the bins and that preview or apply one edit.

    Parameters
    ----------
    server: MCPServer
        The server to add them to.
    store: ModelStore
        The session.

    """
    edit_help = edit_tools.edit_kinds_help()

    @server.tool()
    def list_bins(term: str, revision: str = "current") -> str:
        """List the bins of a feature or of a pair term with their training weight, and the score of a feature bin.

        An edit must name bins that exist, so read the bins first. A continuous bin has its edges. The missing bin and
        the unseen bin have no number, and an edit addresses them by name. For a feature, the result also names the
        pair terms that use the feature, because an edit of a feature changes its main effect only. For a pair term,
        the result lists the bins of the rows and of the columns: these are the numbers that the fields rows and
        columns of an edit of the pair term select.

        Returns
        -------
        str
            For a feature: JSON with the session, the bins (number, label, edges, score, weight, weight_share), the
            missing bin, the unseen bin and the pair terms. For a multiclass model, score is null, class_scores holds
            the score of each class, and classes names the classes in the same order. For a pair term: JSON with the
            session, the term, and rows and columns, each with the feature, its bins (number, label, edges, weight,
            weight_share), the missing bin and the unseen bin.

        """
        with _tool_errors():
            return _json(attrs.asdict(bin_lists.list_bins(store, term, revision)))

    @server.tool(description=f"{_EDIT_WORKFLOW}\n\nCompute the report of one edit and change nothing.\n\n{edit_help}")
    def preview_edit(edit: dict[str, JSONValue], revision: str = "current") -> str:
        """Compute the report of one edit and change nothing.

        Returns
        -------
        str
            JSON with the report (the changed bins with their scores before and after, the share of the training
            weight that they hold, the shift of the weighted mean, and the pair terms that still use the feature),
            its text, and the effect on the rows of the data. The effect is empty, with a note, if the server has no
            data.

        """
        with _tool_errors():
            return _json(attrs.asdict(edit_tools.preview_edit(store, edit_tools.parse_edit(edit), revision)))

    @server.tool(
        description=(
            f"{_EDIT_WORKFLOW}\n\nApply one edit to the session copy of the model, and return the same result as"
            " preview_edit. The reason is the business requirement that the edit serves, in one or two sentences."
            " The history keeps it, and a person reads it later. Pass expected_revision, the head that you read, so"
            " that the call fails if another call changed the model meanwhile.\n\n"
            f"{edit_help}"
        ),
    )
    def apply_edit(edit: dict[str, JSONValue], reason: str, expected_revision: str | None = None) -> str:
        """Apply one edit with the reason for it.

        Returns
        -------
        str
            JSON with the report, its text, the effect on the data and the session (the new head).

        """
        with _tool_errors():
            result = edit_tools.apply_edit(store, edit_tools.parse_edit(edit), reason, expected_revision)
            return _json(attrs.asdict(result))


def _register_constraint_tool(server: MCPServer, store: ModelStore) -> None:
    """Register the tool that checks the business constraints.

    Parameters
    ----------
    server: MCPServer
        The server to add it to.
    store: ModelStore
        The session.

    """

    @server.tool(description=f"{_CONSTRAINT_WORKFLOW}\n\n{edit_tools.constraint_kinds_help()}")
    def check_constraints(
        constraints: list[dict[str, JSONValue]],
        revision: str = "current",
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> str:
        """Find the business constraints that the model breaks, and the edit that repairs each one.

        Returns
        -------
        str
            JSON with the session, the revision that the check read, the number of constraints, and one violation
            (the constraint, a description, the bins, the terms, the excess and the repair edit) for each constraint
            that the model breaks.

        """
        with _tool_errors():
            parsed = [edit_tools.parse_constraint(constraint) for constraint in constraints]
            return _json(attrs.asdict(edit_tools.check_model_constraints(store, parsed, revision, tolerance)))


def _register_effect_tools(server: MCPServer, store: ModelStore) -> None:
    """Register the tools that show the effect of the edits on the data.

    Parameters
    ----------
    server: MCPServer
        The server to add them to.
    store: ModelStore
        The session.

    """

    @server.tool()
    def get_edit_effect(
        subgroup_feature: str | None = None,
        subgroup_value: str | float | None = None,
        revision: str = "current",
    ) -> str:
        """Measure the effect of the edits on the rows of --data, as the Metric Panel of GAM Changer does.

        The result compares three models: the original model, the model before the last edit, and the current model.
        It gives each metric in three scopes: all rows, the rows that the last edit changes, and the rows whose value
        of subgroup_feature is subgroup_value. A global metric hardly moves when a few bins change, so read the affected
        rows and a subgroup before you call an edit harmless. The metrics need --labels; without it, the result counts
        the rows whose prediction or class changes.

        Returns
        -------
        str
            JSON with the session, the counts of changed rows since the original and since the last edit, and for each
            scope the number of rows and the metrics of the three models (accuracy, balanced accuracy, ROC AUC and the
            confusion matrix of a classifier, with a row and a column for each class of a multiclass model, or RMSE,
            MAE and MAPE of a regressor).

        """
        with _tool_errors():
            subgroup = effect_tools.subgroup_of(subgroup_feature, subgroup_value)
            return _json(attrs.asdict(effect_tools.get_edit_effect(store, subgroup, revision)))

    @server.tool()
    def get_affected_profile(revision: str = "current") -> str:
        """Show which subgroups the last edit reaches, as the Feature Panel of GAM Changer does.

        For each other feature, the result gives the share of each bin among the rows that the last edit changes and
        among all rows, and the l1 distance between the two, sorted by distance. A large distance means that the edit
        reaches one subgroup more than others: tell the person, because an edit can then add bias.

        Returns
        -------
        str
            JSON with the session, the number of affected rows and of all rows, and one profile for each feature.

        """
        with _tool_errors():
            return _json(attrs.asdict(effect_tools.get_affected_profile(store, revision)))


def _register_history_tools(server: MCPServer, store: ModelStore) -> None:
    """Register the tools that move in the history and that list it.

    Parameters
    ----------
    server: MCPServer
        The server to add them to.
    store: ModelStore
        The session.

    """

    @server.tool()
    def undo_edit(expected_revision: str | None = None) -> str:
        """Undo the last applied edit. The edit stays in the redo stack until a new edit drops it.

        Pass expected_revision, the head that you read, so that the call fails if another call changed the model.

        Returns
        -------
        str
            JSON with the session after the undo.

        """
        with _tool_errors():
            return _json(attrs.asdict(edit_tools.undo(store, expected_revision)))

    @server.tool()
    def redo_edit(expected_revision: str | None = None) -> str:
        """Apply the edit that the last undo moved to the redo stack.

        Pass expected_revision, the head that you read, so that the call fails if another call changed the model.

        Returns
        -------
        str
            JSON with the session after the redo.

        """
        with _tool_errors():
            return _json(attrs.asdict(edit_tools.redo(store, expected_revision)))

    @server.tool()
    def checkout_edit(revision: str, expected_revision: str | None = None) -> str:
        """Set the model to its state after one commit of the history. The later edits stay in the redo stack.

        Use list_edits for the ids. A read tool with the argument revision shows an earlier model without this call.

        Returns
        -------
        str
            JSON with the session after the checkout.

        """
        with _tool_errors():
            return _json(attrs.asdict(edit_tools.checkout(store, revision, expected_revision)))

    @server.tool()
    def list_edits(*, include_replay_json: bool = False) -> str:
        """List the history of the session as a table of commits.

        Each commit has an id, a time, the feature, the type of the edit, a description, the reason and whether a
        person reviewed it. Use it to tell the person what you changed. Set include_replay_json to get the JSON that
        the option --edits of the server reads.

        Returns
        -------
        str
            JSON with the session, the commits, the ids of the undone edits and, on request, the replay JSON.

        """
        with _tool_errors():
            return _json(attrs.asdict(edit_tools.list_edits(store, include_replay_json=include_replay_json)))


def _register_save_tool(server: MCPServer, store: ModelStore) -> None:
    """Register the tool that saves the edited model. The user turns it on with ``--output-dir``.

    The head and the question are resolvers, so the SDK asks the person in the way that the protocol version needs.
    The head comes first and is fixed for the whole call, so the question and the save describe the same revision.

    Parameters
    ----------
    server: MCPServer
        The server to add it to.
    store: ModelStore
        The session.

    """

    def head() -> str:
        with _tool_errors():
            return save_tools.current_head(store)

    def ask_person(
        message: str,
        expected_revision: str | None,
        revision: Annotated[str, Resolve(head)],
        ctx: Context,
    ) -> Elicit[save_tools.Confirmation] | None:
        with _tool_errors():
            text = save_tools.question(store, message, revision, expected_revision)
        # a client with no form elicitation cannot ask, and a bare `elicitation` capability counts as form support
        capability = ctx.client_capabilities.elicitation if ctx.client_capabilities is not None else None
        cannot_ask = capability is None or (capability.form is None and capability.url is not None)
        # nobody is asked if no edit needs a review, or if the client cannot ask
        return None if text is None or cannot_ask else Elicit(text, save_tools.Confirmation)

    @server.tool(
        description=(
            "Save the edited model and its history into the output directory that the user gave at start. Tell the"
            " person what changed before you call it. The message is the change that the saved model holds, for"
            " example the business requirement that the edits serve. The server asks the person to confirm the edits"
            " and their reasons. If the person refuses, nothing is saved, so ask the person before you try again. If"
            " the client cannot ask, the server saves the model and marks each edit in the history as not reviewed by"
            " a person, and you tell the person that. A save never overwrites a file, and it never changes the model"
            " file of the server. Pass expected_revision, the head that you read, so that the call fails if the model"
            " changed meanwhile."
        ),
    )
    async def save_model(
        message: str,
        answer: Annotated[save_tools.Confirmation | None, Resolve(ask_person)],
        revision: Annotated[str, Resolve(head)],
        expected_revision: str | None = None,  # ruff: ignore[unused-function-parameter] -- the resolver ask_person reads it by name
    ) -> str:
        """Save the edited model with the message of the change.

        Returns
        -------
        str
            JSON with the file names, who confirmed the save (``confirmation``), the commit of the save and the edits
            that it holds.

        """
        confirmed = None if answer is None else answer.confirm
        with _tool_errors():
            result = await asyncio.to_thread(save_tools.save_model, store, message, revision, confirmed=confirmed)
            return _json(attrs.asdict(result))


def _register_llm_tools(server: MCPServer, store: ModelStore, llm: ModelOptions) -> None:
    @server.tool()
    async def describe_graph(
        term: str,
        mode: GraphMode = GraphMode.TEXT,
        vision_fallback: VisionFallback = VisionFallback.RAISE,
    ) -> str:
        """Ask a language model to describe the graph of one term in words. This costs money and takes seconds.

        term is a feature name, or the name of a pair term such as ``"age & income"``. The description of a feature
        names the pair terms that the feature also acts in. mode chooses what the language model gets: ``text`` (the
        graph text), ``vision`` (an image of the graph) or ``mixed`` (both). An image needs a language model that reads
        images. vision_fallback chooses what happens if it reads none: ``raise`` gives an error, and ``text`` describes
        the graph text.

        Returns
        -------
        str
            The description.

        """
        with _tool_errors():
            graph = GraphOptions(mode=mode, vision_fallback=vision_fallback)
            return await llm_tools.describe_graph(store, llm, term, graph)

    @server.tool()
    async def describe_model(
        mode: GraphMode = GraphMode.TEXT,
        vision_fallback: VisionFallback = VisionFallback.RAISE,
        *,
        describe_pairs: bool = False,
    ) -> str:
        """Ask a language model to describe the whole model in words.

        The first call is slow, and the server keeps the result of each mode and each value of describe_pairs. mode and
        vision_fallback work as in describe_graph. By default the description covers the main effects, and the text
        names the pair terms that it leaves out. Set describe_pairs to describe each pair term too, with one more slow
        conversation for each. If the description of some terms failed, for example after a rate limit, the text covers
        the other terms, and failed_terms names each failed term with its error. Call the tool again to
        describe them.

        Returns
        -------
        str
            JSON with the description in text, the features that it leaves out in skipped_features, and the
            terms that failed in failed_terms. The text names the pair terms that it leaves out.

        """
        with _tool_errors():
            graph = GraphOptions(mode=mode, vision_fallback=vision_fallback)
            description = await llm_tools.describe_model(store, llm, graph, describe_pairs=describe_pairs)
            return _json(attrs.asdict(description))

    @server.tool()
    async def propose_difficulties(
        instance: Mapping[str, FeatureValue] | None = None,
        row: int | None = None,
        cost_strategy: explain_tools.CostStrategyName = explain_tools.CostStrategyName.UNIT,
    ) -> str:
        """Ask a language model how hard the change of each input is for the person, with a reason for each input.

        Use it when the person cannot say which changes are easy. Show the proposal to the person and let them
        correct it, because the model can be wrong, and mark an input that cannot change as immutable instead. The
        call costs money and runs no search.

        Returns
        -------
        str
            JSON with the difficulty, the multiplier and the reason of each input, and the arguments difficulty,
            cost_strategy and difficulty_from_model to pass to explain_prediction.

        """
        with _tool_errors():
            advice = await llm_tools.propose_feature_difficulties(store, llm, instance, row, cost_strategy)
            return _json(attrs.asdict(advice))


app: cyclopts.App = cyclopts.App(
    name="ebaml-mcp",
    help="Serve a fitted EBM to an MCP client.",
    result_action="return_value",
)


@app.default
def serve(  # ruff: ignore[too-many-parameters] -- one parameter for each option of the command
    *,
    model: Path,
    data: Path | None = None,
    llm: str | None = None,
    transport: Transport = Transport.STDIO,
    host: str = "127.0.0.1",
    port: int = 8000,
    output_dir: Path | None = None,
    edits: Path | None = None,
    labels: str | None = None,
) -> None:
    """Load the EBM and run the MCP server.

    Parameters
    ----------
    model: Path
        EBM in a skops file, which runs no code, or in a pickled or joblib file, which does.
    data: Path, optional
        Parquet or CSV file with the rows for the row argument.
    llm: str, optional
        PROVIDER/MODEL of the LLM tools. Without it the server has none.
    transport: Transport
        How the server talks to the client.
    host: str
        The address that the ``streamable-http`` transport listens on. Use ``0.0.0.0`` to accept other computers.
    port: int
        The port that the ``streamable-http`` transport listens on.
    output_dir: Path, optional
        The directory where the tool ``save_model`` writes the edited model and its history. The server creates it if it
        does not exist. Without it, the server has no ``save_model`` tool.
    edits: Path, optional
        The history file of an earlier session (``*.history.json``). The server replays it, so the work goes on. The
        server refuses a history that started from another model.
    labels: str, optional
        The column of the data that holds the true outcome of each row. The effect tools compute the metrics from it.

    """
    # structlog prints to stdout by default, and a stdio server speaks JSON-RPC there, so a log line would corrupt it
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))
    store = ModelStore(
        ebm=load_model(model),
        data=load_data(data) if data else None,
        output_directory=output_dir,
        label_column=labels,
    )
    store.labels()  # a label column that the data lacks fails at start, not at the first tool call
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    if edits is not None:
        store.session = EditSession.replay(store.original, edits.read_bytes())
    server = create_server(store, ModelOptions.parse(llm) if llm else None)
    # The stdio transport takes no address, and the streamable-http transport takes it when it runs.
    if transport is Transport.STREAMABLE_HTTP:
        server.run(transport=transport.value, host=host, port=port)
    else:
        server.run(transport=transport.value)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ``ebaml-mcp`` command.

    Parameters
    ----------
    argv: Sequence[str], optional
        The arguments. The default is the command line.

    """
    app(None if argv is None else list(argv))
