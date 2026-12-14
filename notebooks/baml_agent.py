"""A marimo notebook that runs the BAML agent: a language model that explains an EBM through the ``ebaml-mcp`` tools."""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import shutil
    import subprocess  # ruff: ignore[suspicious-subprocess-import] -- the notebook runs the baml command, which is the interface that it shows
    import sys
    import tempfile
    from pathlib import Path

    import marimo as mo
    import msgspec
    import numpy as np
    import polars as pl
    import skops.io
    from interpret.glassbox import ExplainableBoostingClassifier
    from mcp import Client, StdioServerParameters

    return (
        Client,
        ExplainableBoostingClassifier,
        Path,
        StdioServerParameters,
        mo,
        np,
        msgspec,
        os,
        pl,
        shutil,
        skops,
        subprocess,
        sys,
        tempfile,
    )


@app.cell
def _(mo) -> None:
    mo.md(r"""
    # The BAML agent

    The [MCP server](mcp-notebook.md) gives a client the tools to read an EBM, to explain one prediction, to check
    business constraints, and to edit the model. This notebook runs a client that is a language model. The BAML
    function `explain_with_mcp` starts `ebaml-mcp`, offers its tools to the model, lets the model call them, and
    returns the report together with the list of tool calls. You learn which tools the agent gets, how its prompt
    tells it to use them, how to run the agent from the `baml` command, and how to read what it did.

    - You need no data download. The notebook fits a small EBM on made-up data.
    - You need the BAML toolchain (`baml`, version 0.26 or later) and the `mcp` extra: `pip install "ebaml[mcp]"`.
    - Every step runs without a key, except the last button. It sends real requests to an LLM. The default model
      needs `OPENROUTER_API_KEY`.
    """)


@app.cell
def _(Path, mo, os, shutil):
    project_root = Path(__file__).resolve().parent.parent
    # BAML puts its tools in ~/.baml/bin, and an older `baml` has no `describe`
    baml_path = os.pathsep.join([str(Path.home() / ".baml" / "bin"), os.environ.get("PATH", "")])
    baml_command = shutil.which("baml", path=baml_path)
    mo.stop(
        baml_command is None,
        mo.callout(
            mo.md("The `baml` command is not on the path. Install the BAML toolchain, then reopen the notebook."),
            kind="danger",
        ),
    )
    mo.callout(mo.md(f"Found `baml` at `{baml_command}`."), kind="success")
    return baml_command, baml_path, project_root


@app.cell
def _(baml_command, baml_path, os, project_root, subprocess):
    def run_baml(*arguments: str, drop_key: bool = False, timeout: float = 600) -> str:
        """Run ``baml`` in the project and give its output.

        The key of the environment is replaced by a dummy, because the offline tests need a variable that exists.
        With ``drop_key``, the variable is removed, to show the error of a missing key.

        Returns
        -------
        str
            The standard output and the standard error of the command, without BAML warnings.

        """
        environment = {**os.environ, "PATH": baml_path}
        if drop_key:
            environment.pop("OPENROUTER_API_KEY", None)
        completed = subprocess.run(
            [baml_command, *arguments],
            cwd=project_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        lines = (completed.stdout + completed.stderr).splitlines()
        return "\n".join(line for line in lines if "warning[" not in line and line.strip())

    return (run_baml,)


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Fit and save a model

    The agent reaches the model through the server, so the server needs a saved model and a file with rows. The
    notebook fits a binary classifier on three features and saves it with `skops.io`. The data file also holds the
    true outcome in the column `approved`. The server reads it with `--labels approved`, so the effect of an edit
    comes with the accuracy before and after it.
    """)


@app.cell
def _(ExplainableBoostingClassifier, Path, np, pl, skops, tempfile):
    workdir = Path(tempfile.mkdtemp(prefix="ebaml-agent-"))
    random_generator = np.random.default_rng(0)
    people = pl.DataFrame(
        {
            "age": random_generator.integers(18, 80, 500),
            "income": random_generator.normal(50, 15, 500).round(1),
            "city": random_generator.choice(["north", "south"], 500),
        },
    )
    score = (
        (people["age"].to_numpy() - 40) / 20
        + (people["income"].to_numpy() - 50) / 15
        + (people["city"].to_numpy() == "north")
        + random_generator.normal(size=500)
    )
    approval_threshold = 0.5
    approved = (score > approval_threshold).astype(int)
    classifier = ExplainableBoostingClassifier(feature_names=people.columns, interactions=0, random_state=0)
    classifier.fit(people, approved)
    model_file = workdir / "model.skops"
    data_file = workdir / "train.parquet"
    skops.io.dump(classifier, model_file)
    people.with_columns(approved=pl.Series(approved)).write_parquet(data_file)
    return data_file, model_file


@app.cell
def _(Path, sys):
    # the ebaml-mcp script that `pip install "ebaml[mcp]"` puts next to the Python of this notebook
    server_command = str(Path(sys.executable).parent / "ebaml-mcp")
    return (server_command,)


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## The function

    `baml describe` prints the signature of a BAML function. `command` and `args` start the MCP server. The model
    does not appear in the signature, because the default is the model of the BAML file. Pass `model` to choose
    another one.
    """)


@app.cell
def _(mo, run_baml) -> None:
    mo.md(f"```baml\n{run_baml('describe', 'explain_with_mcp', '--budget', '30').split('//#')[0].strip()}\n```")


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## The tools that the agent gets

    The agent gets every tool that the server offers. The server below starts as the agent starts it, so the list
    shows what the model sees. The tools fall into groups by their job. The save tool exists only with
    `--output-dir`, and the tools that ask another language model exist only with `--llm`.
    """)


@app.cell
async def _(Client, StdioServerParameters, data_file, mo, model_file, server_command):
    tool_groups = {
        "Read the model": ["get_model_summary", "list_features", "get_graph", "get_graph_image", "list_bins"],
        "Explain one prediction": ["explain_prediction"],
        "Check business constraints": ["check_constraints"],
        "Edit the model": ["preview_edit", "apply_edit"],
        "Measure the effect of an edit": ["get_edit_effect", "get_affected_profile"],
        "Move in the history": ["list_edits", "undo_edit", "redo_edit", "checkout_edit"],
        "Save the edited model (`--output-dir`)": ["save_model"],
        "Ask another language model (`--llm`)": ["describe_feature", "describe_model", "propose_difficulties"],
    }
    catalog_server = StdioServerParameters(
        command=server_command,
        args=["--model", str(model_file), "--data", str(data_file), "--labels", "approved"],
    )
    async with Client(catalog_server) as catalog_session:
        offered_tools = {tool.name for tool in (await catalog_session.list_tools()).tools}
    catalog_rows = [
        f"| {group} | {', '.join(f'`{name}`' for name in names)} | {'yes' if set(names) <= offered_tools else 'no'} |"
        for group, names in tool_groups.items()
    ]
    grouped_tools = {name for names in tool_groups.values() for name in names}
    mo.md(
        f"The server offers **{len(offered_tools)}** tools with these options.\n\n"
        "| Job | Tools | Offered here |\n| --- | --- | --- |\n"
        + "\n".join(catalog_rows)
        + "\n\n"
        + (
            f"Tools in no group: {', '.join(sorted(offered_tools - grouped_tools))}."
            if offered_tools - grouped_tools
            else ""
        ),
    )


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## The tool policy

    A tool that edits the model changes real predictions, so the prompt of the agent holds a tool policy. The report
    of `explain_with_mcp` and the chat of `chat_with_mcp` share it, so both agents follow the same rules. The policy
    says:

    - Pass the inputs that the person cannot change to `explain_prediction`, so a plan does not move them.
    - Check a business requirement with `check_constraints`, and preview each repair with `preview_edit` before the
      report recommends it.
    - Apply an edit only when the question asks for that change, and then measure its effect on the data and on the
      subgroups.
    - Save the model only on request.
    - Call the tools that ask another language model only on request, because they cost money and are not exact.

    The text below is the policy as the model reads it.
    """)


@app.cell
def _(mo, msgspec, run_baml) -> None:
    # `baml run` prints the string as JSON text
    mo.md(f"```text\n{msgspec.json.decode(run_baml('run', '-e', 'root.mcp_tool_policy()')).strip()}\n```")


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Test the loop with no key

    The BAML test `explain_with_tools` runs the same loop as the agent, but with a scripted model and a fake tool.
    The scripted model asks for the tool `get_model_summary` in its first turn and writes the report in its second
    turn. The test checks that the loop ran the tool, that `tool_calls` names it, and that the usage adds up. The
    other tests check that the prompts of the report and of the chat hold the tool policy. The tests send no
    request, so they need no key. Run them after each change of the prompts or of the loop.
    """)


@app.cell
def _(mo, run_baml) -> None:
    mo.md(
        "```text\n"
        + run_baml(
            "test",
            "-i",
            "root::explain_with_tools*",
            "-i",
            "root::*tool policy*",
            "-i",
            "root::the agent*",
            "-i",
            "root::the chat keeps*",
        )
        + "\n```",
    )


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Two setup problems and their fixes

    Both problems show in the first seconds, and neither costs money. The agent starts the server before it sends the
    first request, so a problem with the key shows after the server started.

    1. **A missing key.** The error says which variable the provider needs. Set `OPENROUTER_API_KEY`, or pass a
       `model` with another provider.
    2. **A server that does not start.** The error names the command. Give the path of `ebaml-mcp` in `command`.
    """)


@app.cell
def _(data_file, mo, model_file, msgspec, run_baml, server_command):
    server_arguments = ["--model", str(model_file), "--data", str(data_file), "--labels", "approved"]

    def explain_expression(
        question: str,
        command: str,
        arguments: list[str],
        model_literal: str = "null",
        max_steps: int = 12,
    ) -> str:
        """Write the BAML call of the agent. JSON text is a valid BAML string or list literal.

        Returns
        -------
        str
            The expression for ``baml run -e``.

        """
        return (
            f"root.explain_with_mcp({msgspec.json.encode(question).decode()}, {msgspec.json.encode(command).decode()}, "
            f"{msgspec.json.encode(arguments).decode()}, model = {model_literal}, max_steps = {max_steps})"
        )

    missing_key_output = run_baml(
        "run",
        "-e",
        explain_expression("Which features matter?", server_command, server_arguments),
        drop_key=True,
    )
    missing_server_output = run_baml(
        "run",
        "-e",
        explain_expression("Which features matter?", "no-such-server", []),
    )
    missing_key_message = missing_key_output.splitlines()[-1]
    missing_server_message = missing_server_output.splitlines()[-1]
    mo.md(
        f"**Missing key**\n\n```text\n{missing_key_message}\n```\n\n"
        f"**Server that does not start**\n\n```text\n{missing_server_message}\n```",
    )
    return explain_expression, server_arguments


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Run the agent

    The last cells send **real requests**. The agent makes one request for each step, and a step is one round of tool
    calls. A report usually takes three to six requests. The default model is the free model of OpenRouter, so the
    cost is zero, but the free model can be slow or rate limited.

    Pick an example question, or type your own. Each example needs a different group of tools, so you can compare
    the tool calls of the runs. To use another model, type `PROVIDER/MODEL` (for example `openai/gpt-4o-mini`), as
    the page "Choosing the model" explains. Leave the field empty for the default.

    The server of `explain_with_mcp` stops after the report, so an edit of the last example is gone after the run.
    To edit the model over several questions, use the [chat notebook](chat-notebook.md): the server of the chat
    stays up and keeps each edit.
    """)


@app.cell
def _(mo, os):
    key_from_env = bool(os.environ.get("OPENROUTER_API_KEY"))
    api_key_input = None if key_from_env else mo.ui.text(kind="password", label="OpenRouter API key", full_width=True)
    key_status = (
        mo.callout("Loaded `OPENROUTER_API_KEY` from the environment.", kind="success")
        if key_from_env
        else mo.vstack([mo.callout("`OPENROUTER_API_KEY` is not set in the environment.", kind="warn"), api_key_input])
    )
    key_status
    return (api_key_input,)


@app.cell
def _(mo):
    example_questions = {
        "Read the model": "Which features drive the model, and is any effect surprising?",
        "Explain one prediction": (
            "Explain the prediction for row 3 of the data. The person cannot change their city or their age."
            " What is the smallest change that flips the decision?"
        ),
        "Check a business requirement": (
            "Our policy says that the approval must not fall when the income grows. Does the model meet it? If not,"
            " propose a repair and its effect on the data, but do not change the model."
        ),
        "Apply an edit": (
            "Make the effect of income increasing, so that the approval never falls when the income grows. Apply the"
            " repair, then tell me how many predictions changed and whether one city is reached more than the other."
        ),
    }
    example_choice = mo.ui.dropdown(options=example_questions, value="Read the model", label="Example question")
    example_choice
    return (example_choice,)


@app.cell
def _(example_choice, mo):
    question_input = mo.ui.text_area(value=example_choice.value, label="Question", full_width=True)
    model_input = mo.ui.text(placeholder="openai/gpt-4o-mini", label="Model (optional)")
    step_slider = mo.ui.slider(3, 20, value=12, label="Most steps")
    agent_button = mo.ui.run_button(label="Run the agent")
    mo.vstack([question_input, model_input, step_slider, agent_button])
    return agent_button, model_input, question_input, step_slider


@app.cell
def _(
    agent_button,
    api_key_input,
    explain_expression,
    mo,
    model_input,
    msgspec,
    os,
    question_input,
    run_baml,
    server_arguments,
    server_command,
    step_slider,
):
    mo.stop(not agent_button.value, mo.md("*Press the button to send the requests.*"))
    typed_key = api_key_input.value if api_key_input is not None else ""
    if typed_key:
        # a typed key lives in this process only, and the baml child process inherits it
        os.environ["OPENROUTER_API_KEY"] = typed_key
    mo.stop(not os.environ.get("OPENROUTER_API_KEY"), mo.callout("Set `OPENROUTER_API_KEY` first.", kind="warn"))
    chosen_model = model_input.value.strip()
    provider, _, model_name = chosen_model.partition("/")
    model_literal = (
        f"ModelSpec {{ provider: {msgspec.json.encode(provider).decode()}, "
        f"model: {msgspec.json.encode(model_name).decode()} }}"
        if model_name
        else "null"
    )
    agent_output = run_baml(
        "run",
        "-e",
        explain_expression(
            question_input.value,
            server_command,
            server_arguments,
            model_literal,
            max_steps=step_slider.value,
        ),
        "--output-format",
        "json",
    )
    return (agent_output,)


@app.cell
def _(agent_output, mo, msgspec):
    try:
        agent_result = msgspec.json.decode(agent_output[agent_output.index("{") :])
    except (ValueError, msgspec.DecodeError):
        mo.stop(
            predicate=True,
            output=mo.callout(mo.md(f"The agent failed:\n\n```text\n{agent_output}\n```"), kind="danger"),
        )
    mo.vstack(
        [
            mo.md("### Tools that the model called, in order"),
            mo.md("\n".join(f"{step}. `{name}`" for step, name in enumerate(agent_result["tool_calls"], start=1))),
            mo.md(
                f"The model sent **{agent_result['usage']['input_tokens']}** input tokens and wrote "
                f"**{agent_result['usage']['output_tokens']}** output tokens.",
            ),
            mo.md("### Report"),
            mo.md(agent_result["report"]),
        ],
    )


@app.cell
def _(mo) -> None:
    mo.md(r"""
    ## Read the result

    `tool_calls` shows the evidence. A report with no tool call rests on nothing, so do not trust it. Every good run
    starts with `get_model_summary` and `list_features`. The calls that follow depend on the question:

    | Question | A good run then calls |
    | --- | --- |
    | Read the model | `get_graph` for the features that matter, and `list_bins` for exact bins. |
    | Explain one prediction | `explain_prediction`, with the inputs that cannot change in `immutable`. |
    | Check a business requirement | `check_constraints`, then `preview_edit` for each repair, and no `apply_edit`. |
    | Apply an edit | `preview_edit`, `apply_edit`, `get_edit_effect` and `get_affected_profile`. |

    - A run that calls `apply_edit` for a question that asks for no change breaks the tool policy. Report it as a
      prompt problem.
    - Compare each number of the report with the output of the tool in the
      [MCP server notebook](mcp-notebook.md). The tools are exact, and the model only puts them in words.
    - The same loop runs on tools that you supply. `explain_with_tools` takes a list of `ai.tools.Tool`, for example
      the tools of another MCP server.
    """)


if __name__ == "__main__":
    app.run()
