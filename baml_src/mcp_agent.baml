// An agent that explains an EBM through an MCP server. `explain_with_mcp` starts the server (the `ebaml-mcp` command),
// offers its tools to the model, lets the model call them, and returns the final report with the list of calls.

// What the agent returns: the answer, and the tools that it called, in order. A caller checks `tool_calls` to see
// that the answer rests on tool results.
class McpAgentReport {
    report: string,
    tool_calls: string[],
    usage: TokenUsage,
}

function mcp_agent_system_msg() -> string {
    `You are a data scientist who explains a fitted Explainable Boosting Machine (EBM) to a colleague. An EBM is a sum of one graph per term. A term is a feature, or a pair of features such as "age & income", so each graph shows exactly how its feature or pair moves the prediction. You reach the model only through tools, and every tool result is exact. Quote only numbers, ranges and effects that a tool returned, because the colleague acts on your report and an invented number would mislead. Say when you did not check something. The tools can also edit the model, and an edit changes real predictions, so you change the model only when the colleague asks for that change.`
}

// How to use the tools that a question needs beyond the reading tools. The report and the chat share it, so the two
// agents follow one policy for edits, constraints and the tools that ask another language model.
function mcp_tool_policy() -> string {
    `
        <tool_policy>
        - For a plan that changes one prediction, pass the inputs that the colleague cannot change as immutable, the values that they can reach as allowed, and the hard changes as difficulty to explain_prediction, because a plan that moves a fixed input is useless to them. The facts give the new value of a numeric input as a range such as [20, 25), which contains 20 and not 25. If the colleague asks for one value, name one number inside the range, because every value of the range changes the score of that input in the same way and a person can act on one number more easily.
        - For a question about the features that fix a prediction whatever the values of the others are, call explain_prediction and leave the minimum support out, because the person who started you chose which values count as realistic. The words "whatever the values are" keep that choice. If the facts say that rare values were left out, say in your answer that the set holds for realistic values of the other features, because a rare value can break it. Ask for a minimum support of 0 only if the colleague asks about rare or extreme values. Name the confidence of the set that you give: the sufficient reason holds at the confidence level of the call, and the fitted sufficient reason holds for the model as fitted only. If the sufficient reason is null and the facts give a fitted sufficient reason, give the fitted set as your answer, and say that the uncertainty of the model can break it. The colleague can use a weaker set when they know its limit, and "cannot tell" hides it. Say that no set was found only if both are null.
        - For a question about a group of rows, such as "how many people over 40 does the model reject" or "how often is the model right for them", call get_row_counts with the conditions of the group. To compare two groups, call it once for each group.
        - For a business requirement, such as "the approval must not fall when the income grows", call check_constraints. Each violation comes with a repair edit. Call preview_edit with the repair and read its report and its effect on the rows before you recommend it, because a repair that looks small can change many predictions.
        - Call apply_edit only for a change that the colleague asked for, with their requirement as the reason. After it, call get_edit_effect and get_affected_profile, and say if the edit reaches one subgroup more than the others, because such an edit can add bias. Call check_constraints again after a repair, because a repair of one requirement can break another.
        - Call save_model only when the colleague asks you to save the model.
        - You write the answer from exact tool results. describe_graph, describe_model and propose_difficulties ask another language model, cost money and are not exact, so call them only when the colleague asks for them.
        </tool_policy>
    `
}

function mcp_agent_user_msg(question: string) -> string {
    `
        ${mcp_tool_policy()}

        <instructions>
        1. Call get_model_summary, then list_features, because every later step needs the kind of the model, the names of its features and its pair terms.
        2. If the question concerns the whole model or some features, read the graph of every term that matters with get_graph, the most important first. The graph of a feature shows its main effect only, so also read the pair terms of that feature: its effect can change with the other feature of the pair. Call list_bins when you need the exact bins, their scores or their training weights.
        3. If the question concerns one prediction, call explain_prediction.
        4. If the question states a business requirement or asks for an edit, follow the tool policy.
        5. Write the report in plain prose paragraphs. Name the strongest effects with their ranges, and name any surprising or non-monotonic region, because the reader checks it against business knowledge. For an edit, name the bins, the scores before and after, and the number of rows whose prediction changes.
        </instructions>

        <question>
        ${question}
        </question>
    `
}

// One message of a chat: who wrote it, and the text.
class ChatTurn {
    speaker: "user" | "assistant",
    text: string,
}

function mcp_chat_system_msg() -> string {
    `${mcp_agent_system_msg()} You chat with the colleague, so answer the latest message and use the earlier messages as context for follow-up questions.`
}

// The earlier messages as one block of text, so a follow-up such as "and what if the income were higher?" has its
// context. The tool results of earlier turns are not kept, so the model calls a tool again when it needs a number.
function conversation_text(history: ChatTurn[]) -> string {
    history
        .map((turn) -> {
            `<${turn.speaker}>\n${turn.text}\n</${turn.speaker}>`
        })
        .join("\n")
}

function mcp_chat_user_msg(question: string, history: ChatTurn[]) -> string {
    `
        <conversation>
        ${conversation_text(history)}
        </conversation>

        ${mcp_tool_policy()}

        <instructions>
        1. Call only the tools that the latest message needs. Call a tool again if you need a number from an earlier turn.
        2. To explain one prediction, call explain_prediction with the number of a row of the data, or with the value of every feature. If the colleague gives neither, ask for one of them.
        3. The model stays loaded for the whole chat, and it keeps each edit that you apply. If the colleague asks what changed, call list_edits. If they ask to take back an edit, call undo_edit.
        4. Answer in plain prose, in a few sentences, because the colleague reads it in a terminal. Quote only numbers that a tool returned, and round them to three digits, because a longer number hides the point.
        </instructions>

        <message>
        ${question}
        </message>
    `
}

// The agent loop. The model sees the system message and the question, and `ToolRequested` events fill `tool_calls`.
function McpExplainer(question: string) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${mcp_agent_system_msg()}
        ${role("user")}
        ${mcp_agent_user_msg(question)}
    `
}

// One answer in a chat. `history` holds the messages before `question`.
function McpChat(question: string, history: ChatTurn[]) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${mcp_chat_system_msg()}
        ${role("user")}
        ${mcp_chat_user_msg(question, history)}
    `
}

// The tool-calling loop for any spec, on tools that the caller supplies. The server gives the tools in
// `explain_with_mcp` and `chat_with_mcp`, and the offline tests pass tools with fixed results.
function run_with_tools(
    spec: ai.FunctionSpec<string>,
    tools: ai.tools.Tool[],
    client: ai.Client? = null,
    model: ModelSpec? = null,
    max_steps: int = 12,
) -> McpAgentReport {
    let tool_calls: string[] = [];
    let samples: TokenSample[] = [];
    let agent = ai.Agent.new(
        max_steps = max_steps,
        client = select_client(client, model, short_defaults()),
        on_event = (event) -> {
            if let call: ai.events.ToolRequested = event {
                tool_calls.push(call.name);
            };
            if let model_call: ai.events.ModelCall = event {
                let sample = sample_of(model_call);
                if (sample != null) {
                    samples.push(sample);
                };
            };
        },
    );
    //# The spec carries the tools of the caller. The generated spec has none, because the tools are known at run time.
    let result = agent.run(ai.FunctionSpec {
        ...spec,
        toolbox: ai.tools.Toolbox.new(tools),
    });
    let usage = TokenUsage {
        input_tokens: 0,
        output_tokens: 0,
        samples: samples,
    };
    for (let entry in result.usage) {
        usage = add_usage(usage, TokenUsage {
            input_tokens: entry.usage.input_tokens ?? 0,
            output_tokens: entry.usage.output_tokens ?? 0,
            samples: [],
        });
    }
    McpAgentReport {
        report: result.value,
        tool_calls: tool_calls,
        usage: usage,
    }
}

function explain_with_tools(
    question: string,
    tools: ai.tools.Tool[],
    client: ai.Client? = null,
    model: ModelSpec? = null,
    max_steps: int = 12,
) -> McpAgentReport {
    run_with_tools(
        McpExplainer@spec(question),
        tools,
        client = client,
        model = model,
        max_steps = max_steps,
    )
}

// One chat answer on tools that the caller supplies.
function chat_with_tools(
    question: string,
    history: ChatTurn[],
    tools: ai.tools.Tool[],
    client: ai.Client? = null,
    model: ModelSpec? = null,
    max_steps: int = 12,
) -> McpAgentReport {
    run_with_tools(
        McpChat@spec(question, history),
        tools,
        client = client,
        model = model,
        max_steps = max_steps,
    )
}

// Entry point called from Python or the command line. `command` and `args` start the MCP server, for example
// `ebaml-mcp` with `["--model", "model.skops", "--data", "train.parquet"]`. The connection closes on every path.
function explain_with_mcp(
    question: string,
    command: string,
    args: string[],
    client: ai.Client? = null,
    model: ModelSpec? = null,
    max_steps: int = 12,
) -> McpAgentReport {
    //# Start the server and read its tool catalog.
    let connection = ai.mcp.Connection.connect("ebaml", command, args);
    defer { connection.close() }
    //# Let the model call the tools, then return its report.
    explain_with_tools(
        question,
        connection.tools(),
        client = client,
        model = model,
        max_steps = max_steps,
    )
}

// A chat in the terminal. The server starts once and stays up for the whole chat, so a later question is fast, and a
// tool that changes the model keeps its change. `baml.io.input` reads end-of-input as an empty line, so an empty line
// ends the chat. A failed turn (a rate limit, a refused key) prints its error and the chat goes on, because the
// colleague can ask again.
function chat_with_mcp(
    command: string,
    args: string[],
    client: ai.Client? = null,
    model: ModelSpec? = null,
    max_steps: int = 12,
) -> int {
    //# Start the server once and read its tool catalog.
    let connection = ai.mcp.Connection.connect("ebaml", command, args);
    defer { connection.close() }
    let tools = connection.tools();
    let history: ChatTurn[] = [];
    baml.io.println(
        "Ask about the model, or about one prediction. Press Enter on an empty line to leave.",
    );
    //# Read a message, answer it with the tools, and keep both in the history.
    while (true) {
        let message = baml.io.input("you> ").trim();
        if (message.length() == 0) {
            break;
        };
        let reply = chat_with_tools(
            message,
            history,
            tools,
            client = client,
            model = model,
            max_steps = max_steps,
        ) catch_all (error) {
            _ => {
                McpAgentReport {
                    report: `This turn failed: ${error}`,
                    tool_calls: [],
                    usage: TokenUsage {
                        input_tokens: 0,
                        output_tokens: 0,
                        samples: [],
                    },
                }
            },
        };
        baml.io.println(`\n${reply.report}\n`);
        if (reply.tool_calls.length() > 0) {
            baml.io.eprintln(`(tools: ${reply.tool_calls.join(", ")})`);
        };
        history.push(ChatTurn {
            speaker: "user",
            text: message,
        });
        history.push(ChatTurn {
            speaker: "assistant",
            text: reply.report,
        });
    }
    history.length() / 2
}
