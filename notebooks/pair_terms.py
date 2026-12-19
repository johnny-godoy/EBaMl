"""A marimo notebook that shows the pair terms of an EBM: their table, their heat map, their words and their tools."""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    import tempfile
    from pathlib import Path

    import marimo as mo
    import msgspec
    import numpy as np
    import polars as pl
    import skops.io
    from interpret.glassbox import ExplainableBoostingClassifier

    from ebaml import (
        Bins,
        DescribeEBMRequest,
        DescribePairGraphRequest,
        EBMGraphSimplificationError,
        EditSession,
        ExplainInstanceRequest,
        LocalOptions,
        PairGraph,
        PairImageOptions,
        PairTextOptions,
        PurifyPairTerm,
        RecourseOptions,
        SetCells,
        UnsupportedModelError,
        UserCost,
        WholeGraph,
        check_token_budget,
        compute_local_facts,
        describe_ebm,
        describe_pair_graph,
        explain_instance,
        model_structure,
        pair_graph_png,
        save_gamchanger,
    )

    return (
        Bins,
        DescribeEBMRequest,
        DescribePairGraphRequest,
        EBMGraphSimplificationError,
        EditSession,
        ExplainableBoostingClassifier,
        ExplainInstanceRequest,
        LocalOptions,
        PairGraph,
        PairImageOptions,
        PairTextOptions,
        Path,
        PurifyPairTerm,
        RecourseOptions,
        SetCells,
        UnsupportedModelError,
        UserCost,
        WholeGraph,
        check_token_budget,
        compute_local_facts,
        describe_ebm,
        describe_pair_graph,
        explain_instance,
        mo,
        model_structure,
        msgspec,
        np,
        pair_graph_png,
        pl,
        save_gamchanger,
        skops,
        sys,
        tempfile,
    )


@app.cell
def _(mo) -> None:
    mo.md(r"""
    # Pair terms

    An EBM that you fit with `interactions=N` adds pair terms to the main effects. A pair term is a graph of two
    features, such as `"age & income"`: the score that it adds depends on both values together. This notebook shows how
    EBaMl finds the pair terms, writes their table, draws their heat map, describes them in words and serves them to
    an agent.

    - You need no data download: the notebook fits a small EBM on made-up data.
    - Everything outside the buttons runs without a key and sends no request to an LLM.
    - The buttons send real requests. The default model, `openrouter/free`, needs `OPENROUTER_API_KEY`.
    - The section on the MCP server needs the extra `mcp`, and the heat map needs the extra `vision`:
      `pip install "ebaml[mcp,vision]"`.
    """)


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Fit a model with a pair term

    The made-up approval depends on the age, the income and the city. The effect of the income is strong for young
    people and weak for old people, so the model needs the pair term `age & income` to fit it.
    `interactions=[("age", "income")]` asks `interpret` for that pair term only.
    """)


@app.cell
def _(ExplainableBoostingClassifier, np, pl):
    random_generator = np.random.default_rng(0)
    row_count = 1000
    people = pl.DataFrame(
        {
            "age": random_generator.integers(18, 80, row_count),
            "income": random_generator.normal(50, 15, row_count).round(1),
            "city": random_generator.choice(["north", "south"], row_count),
        },
    )
    youth = (80 - people["age"].to_numpy()) / 62
    income_effect = (people["income"].to_numpy() - 50) / 15
    score = 2 * youth * income_effect + (people["city"].to_numpy() == "north") + random_generator.normal(size=row_count)
    approval_threshold = 0.5
    approved = (score > approval_threshold).astype(int)
    pairwise = ExplainableBoostingClassifier(
        feature_names=people.columns,
        interactions=[("age", "income")],
        random_state=0,
    ).fit(people, approved)
    pairwise.term_names_
    return approved, pairwise, people


@app.cell
def _(mo) -> None:
    mo.md(r"""
    `model_structure` tells which terms the model has. A model with main effects only is `Additive`. A model with pair
    terms is `Pairwise`: `pair_terms` names the pair terms with a score, and `zero_pair_terms` names the pair terms
    whose scores are all zero. A zero pair term changes no prediction, so EBaMl counts it as absent and names it.
    """)


@app.cell
def _(model_structure, pairwise):
    structure = model_structure(pairwise)
    structure


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## The table of a pair term

    `PairGraph.from_ebm` takes the name of the term as `interpret` writes it in `term_names_`. `PairGraph.to_text`
    writes the table that the LLM reads: the bins of the first feature as rows, the bins of the second feature as
    columns, and the score of each cell. The number of cells grows fast, so the text merges neighbouring bins until
    the estimated size fits `max_tokens`. Move the slider to see the table grow or shrink.
    """)


@app.cell
def _(mo):
    pair_budget_slider = mo.ui.slider(4000, 16000, step=1000, value=8000, label="max_tokens", show_value=True)
    pair_budget_slider
    return (pair_budget_slider,)


@app.cell
def _(PairGraph, PairTextOptions, check_token_budget, mo, pair_budget_slider, pairwise):
    pair_graph = PairGraph.from_ebm(pairwise, "age & income")
    pair_text = pair_graph.to_text(
        PairTextOptions(max_tokens=pair_budget_slider.value),
        check_budget=check_token_budget,
    )
    mo.md(f"**{len(pair_text)}** characters.\n\n```text\n{pair_text}\n```")
    return (pair_graph,)


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## The heat map

    `pair_graph_png` draws the same table as a heat map. The column feature is on the horizontal axis, and the color
    scale is centred at 0. A heat map shows no confidence bounds, so the text has them. The vision mode of the
    descriptions sends this image.
    """)


@app.cell
def _(PairImageOptions, mo, pair_graph, pair_graph_png):
    mo.image(pair_graph_png(pair_graph, PairImageOptions(score_axis="log-odds")))


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Errors and their fix steps

    Each error says what to change. The cell below shows two of them, and it sends no request.

    - A term of three or more features is outside the scope of EBaMl, so every entry point refuses it.
    - A table that cannot fit the token budget raises `EBMGraphSimplificationError`.
    """)


@app.cell
def _(
    EBMGraphSimplificationError,
    ExplainableBoostingClassifier,
    PairTextOptions,
    UnsupportedModelError,
    approved,
    check_token_budget,
    mo,
    model_structure,
    pair_graph,
    people,
):
    problems = {}
    triple = ExplainableBoostingClassifier(
        feature_names=people.columns,
        interactions=[("age", "income", "city")],
        random_state=0,
    ).fit(people, approved)
    try:
        model_structure(triple)
    except UnsupportedModelError as structure_error:
        problems["A term of three features"] = structure_error
    try:
        pair_graph.to_text(PairTextOptions(max_tokens=100), check_budget=check_token_budget)
    except EBMGraphSimplificationError as budget_error:
        problems["A budget of 100 tokens"] = budget_error
    mo.vstack([
        mo.callout(mo.md(f"**{name}**: `{type(error).__name__}`\n\n{error}"), kind="danger")
        for name, error in problems.items()
    ])


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Put a pair term in words

    `describe_pair_graph` describes one pair term in plain words. It takes a `DescribePairGraphRequest` with the name of
    the term. The button sends one conversation of three turns.
    """)


@app.cell
def _(mo):
    pair_button = mo.ui.run_button(label="Describe age & income")
    pair_button
    return (pair_button,)


@app.cell
def _(DescribePairGraphRequest, describe_pair_graph, mo, pair_button, pairwise) -> None:
    mo.stop(not pair_button.value, mo.md("Press the button to describe the pair term."))
    with mo.status.spinner("Asking the LLM (three turns)..."):
        pair_words = describe_pair_graph(DescribePairGraphRequest(pairwise, "age & income", num_sentences=4))
    mo.md(pair_words)


@app.cell
def _(mo) -> None:
    mo.md(r"""
    `describe_ebm` describes the main effects only by default, because each pair term costs one more conversation.
    The summary then names the pair terms that it leaves out. `DescribeEBMRequest(describe_pairs=True)` also describes
    each pair term with a score, and the summary covers them. Each button sends one conversation for each term, and
    one for the summary.
    """)


@app.cell
def _(mo):
    summary_buttons = {
        describe_pairs: mo.ui.run_button(label=f"Summarize with describe_pairs={describe_pairs}")
        for describe_pairs in (False, True)
    }
    mo.hstack(list(summary_buttons.values()), justify="start")
    return (summary_buttons,)


@app.cell
def _(DescribeEBMRequest, describe_ebm, mo, pairwise, summary_buttons) -> None:
    pressed = [describe_pairs for describe_pairs, button in summary_buttons.items() if button.value]
    mo.stop(not pressed, mo.md("Press a button to summarize the model."))
    summaries = {}
    with mo.status.progress_bar(total=len(pressed), title="Asking the LLM") as bar:
        for describe_pairs in pressed:
            request = DescribeEBMRequest(pairwise, num_sentences=6, describe_pairs=describe_pairs)
            summaries[describe_pairs] = describe_ebm(request).text
            bar.update()
    mo.vstack([mo.md(f"### describe_pairs={flag}\n\n{text}") for flag, text in summaries.items()])


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Edit a pair term

    An edit of a feature changes its main effect only. Five edits change a pair term: `ShiftCells`, `SetCells`,
    `ScalePairTerm`, `ZeroPairTerm` and `PurifyPairTerm`. `ShiftCells` and `SetCells` select the `rows` and the
    `columns` of the term with the selections of a main effect, and they change the cells where a selected row meets
    a selected column. The report names each changed cell. Nothing here sends a request to an LLM.
    """)


@app.cell
def _(Bins, EditSession, SetCells, WholeGraph, pairwise):
    edit_session = EditSession(pairwise)
    flatten = SetCells("age & income", Bins(0, 3), WholeGraph(), 0.0)
    flatten_report = edit_session.preview(flatten)
    return edit_session, flatten_report


@app.cell
def _(mo) -> None:
    mo.md(r"""
    `PurifyPairTerm` moves the weighted mean of each row and of each column of the pair term into the main effects of
    its two features. The effect that one feature has alone then lives in its main effect, and the pair term holds only
    what the two features do together. The sum of the terms stays the same, so no prediction changes. Nothing purifies
    a model by itself, because a purified pair term has other scores than the model that you fitted.
    """)


@app.cell
def _(PurifyPairTerm, edit_session, np, people):
    purify_report = edit_session.apply(PurifyPairTerm("age & income"), "Show the effect of each feature alone")
    probability_change = np.abs(
        edit_session.model.predict_proba(people) - edit_session.model_at("original").predict_proba(people),
    ).max()
    return probability_change, purify_report


@app.cell
def _(mo) -> None:
    mo.md(r"""
    GAM Changer shows main effects only, so `save_gamchanger` refuses a model with a pair term that has a score. The
    error names the pair terms and the fix: remove them with `RemoveTerms`, or save the model with
    `EditSession.save`.
    """)


@app.cell
def _(Path, UnsupportedModelError, edit_session, mo, save_gamchanger, tempfile):
    refusal = mo.md("The export raised no error.")
    try:
        save_gamchanger(edit_session, Path(tempfile.mkdtemp(prefix="ebaml-pairs-")) / "edit.gamchanger")
    except UnsupportedModelError as error:
        refusal = mo.callout(mo.md(f"`{type(error).__name__}`\n\n{error}"), kind="danger")
    refusal


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Explain one prediction

    With pair terms, the effects do not add up per feature: a change of the age moves the main effect of the age and
    the cell of `age & income`. Sorting the features by their effect is then not exact. `compute_local_facts` writes
    each search as an integer program over the finest bins of each feature, and a solver finds the optimum.
    `LocalOptions.search` must be a `MipCover`, which is the default. The solver proves the optimum up to a small
    margin tolerance, or the result says that it is `UNPROVED` at the time limit. A Lean proof covers the cell
    variables of these programs only. The cell below needs no key.
    """)


@app.cell
def _(LocalOptions, compute_local_facts, pairwise, people):
    applicant = people.row(0, named=True)
    pair_facts = compute_local_facts(pairwise, applicant, LocalOptions(confidence_level=0.9))
    pair_facts.counterfactuals, pair_facts.sufficient_reason, [c.feature for c in pair_facts.contributions]


@app.cell
def _(mo) -> None:
    mo.md(r"""
    The contributions list the pair term `age & income` next to the main effects, with the value of both features.
    The counterfactual names the fewest features to change, and its `minimality` says what the solver proved. Press
    the button to put the facts in words. It sends one request to the LLM of your key.
    """)


@app.cell
def _(mo):
    explain_button = mo.ui.run_button(label="Explain this prediction")
    explain_button


@app.cell
def _(ExplainInstanceRequest, LocalOptions, explain_button, explain_instance, mo, pairwise, people):
    mo.stop(not explain_button.value, mo.md("Press the button to explain the prediction."))
    with mo.status.spinner("Asking the LLM (three explanations, concurrently)..."):
        explanation = explain_instance(
            ExplainInstanceRequest(
                pairwise,
                people.row(0, named=True),
                "The approval depends on the age, the income and the city.",
                local=LocalOptions(confidence_level=0.9),
            ),
        )
    mo.md(f"""
    ### What would have to change

    {explanation.counterfactual}

    ### Which inputs settle it

    {explanation.sufficient_reason}
    """)


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Plan a recourse with pair terms

    A counterfactual is a plan that a person carries out, so it keeps to the limits of `RecourseOptions`: the
    features that must not change, the values that each feature may take, the cost of each change and the most
    changes. The search is the same integer program as above, with the limits as constraints. A pair term needs no
    other option. The cells below need no key. The first cell shows the plan with no limits. The second cell makes
    the income immutable and makes a change of the age three times as hard as any other change.
    """)


@app.cell
def _(LocalOptions, RecourseOptions, UserCost, applicant, compute_local_facts, mo, pairwise):
    open_plan = compute_local_facts(pairwise, applicant, LocalOptions(confidence_level=0.9))
    limited_plan = compute_local_facts(
        pairwise,
        applicant,
        LocalOptions(
            confidence_level=0.9,
            recourse=RecourseOptions(immutable=["income"], costs=UserCost(per_feature={"age": 3.0}), plans=2),
        ),
    )
    mo.vstack([
        mo.md("### No limits"),
        [
            (plan.cost, plan.minimality.value, [change.feature for change in plan.changes])
            for plan in open_plan.counterfactuals
        ],
        mo.md("### Income immutable, age costs 3, two plans"),
        [
            (plan.cost, plan.minimality.value, [change.feature for change in plan.changes])
            for plan in limited_plan.counterfactuals
        ],
    ])


@app.cell
def _(mo) -> None:
    mo.md(r"""
    The `minimality` of each plan says what the solver proved: `SOLVER_PROOF` for the cheapest plan under the limits,
    or `UNPROVED` for the best plan found at the time limit. A plan of the second cell never changes the income, and
    its second plan uses no pair of a feature and a bin of the first plan.
    """)


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Give the pair terms to an agent

    `ebaml-mcp` serves the model to an agent ([The MCP server](https://johnny-godoy.github.io/EBaMl/mcp/)). The
    summary names `pair_terms` and `zero_pair_terms`, and `list_features` lists the pair terms with their importance.
    The graph tools and `list_bins` take a `term`: the name of a feature, or the name of a pair term. An edit of a
    pair term selects its `rows` and `columns` with the bin numbers of `list_bins`. The graph of a feature shows its
    main effect only, so its first line names the pair terms of the feature. The cell starts the real server, calls the
    tools as a client does, and stops the server.
    """)


@app.cell
def _(Path, pairwise, skops, tempfile):
    workdir = Path(tempfile.mkdtemp(prefix="ebaml-pairs-"))
    model_file = workdir / "model.skops"
    skops.io.dump(pairwise, model_file)
    return (model_file,)


@app.cell
async def _(Path, mo, model_file, msgspec, sys):
    from mcp import Client, StdioServerParameters

    # the ebaml-mcp script that `pip install "ebaml[mcp]"` puts next to the Python of this notebook
    server = StdioServerParameters(
        command=str(Path(sys.executable).parent / "ebaml-mcp"),
        args=["--model", str(model_file)],
    )
    async with Client(server) as session:
        tool_summary = msgspec.json.decode((await session.call_tool("get_model_summary", {})).content[0].text)
        tool_list = msgspec.json.decode((await session.call_tool("list_features", {})).content[0].text)
        age_graph = (await session.call_tool("get_graph", {"term": "age"})).content[0].text
        pair_tool_text = (await session.call_tool("get_graph", {"term": "age & income"})).content[0].text
        pair_bins = msgspec.json.decode(
            (await session.call_tool("list_bins", {"term": "age & income"})).content[0].text,
        )
        flatten_edit = {
            "kind": "SetCells",
            "term": "age & income",
            "rows": {"kind": "Bins", "first": 0, "last": 3},
            "columns": {"kind": "WholeGraph"},
            "value": 0.0,
        }
        edit_preview = msgspec.json.decode(
            (await session.call_tool("preview_edit", {"edit": flatten_edit})).content[0].text,
        )
    age_head = "\n".join(age_graph.splitlines()[:4])
    pair_head = "\n".join(pair_tool_text.splitlines()[:8])
    mo.vstack([
        mo.md("### get_model_summary"),
        tool_summary,
        mo.md("### list_features: the pair terms"),
        mo.ui.table(tool_list["pair_terms"], selection=None),
        mo.md(f"### get_graph of age, first lines\n\n```text\n{age_head}\n```"),
        mo.md(f"### get_graph of age & income, first lines\n\n```text\n{pair_head}\n```"),
        mo.md("### list_bins of age & income: the first rows"),
        mo.ui.table(pair_bins["rows"]["bins"][:5], selection=None),
        mo.md(f"### preview_edit of SetCells\n\n{edit_preview['report_text']}"),
    ])


if __name__ == "__main__":
    app.run()
