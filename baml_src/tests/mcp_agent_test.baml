// Offline tests for mcp_agent.baml: a scripted model calls a fake tool, then answers.

// Asks for `get_model_summary` on the first turn, then answers with a text that holds the tool result.
class ToolCallingClient {
    turns: int,
    seen_tools: string[],

    implements ai.Client {
        function provider(self) -> string {
            "scripted"
        }

        function requested_model(self) -> string {
            "scripted"
        }

        function render(self, input: ai.ModelTurnInput) -> baml.http.Request {
            baml.http.Request.from_url("http://scripted.invalid")
        }

        function invoke(self, input: ai.ModelTurnInput) -> ai.ModelTurn {
            self.turns += 1;
            if (self.turns == 1) {
                let turn = scripted_turn("", 10, 5);
                turn.content = [
                    ai.content.ToolUse {
                        id: "call-1",
                        name: "get_model_summary",
                        args: {},
                    },
                ];
                turn.stop_reason = ai.content.StopReason.ToolUse;
                return turn;
            };
            scripted_turn("Report: 2 features.", 20, 8)
        }
    }
}

function fake_summary_tool() -> ai.tools.Tool {
    ai.tools.raw_tool(
        "get_model_summary",
        "Summarize the model.",
        { "type": "object", "properties": {} },
        (args) -> { `{"feature_count": 2}` },
    )
}

test "explain_with_tools runs the tool the model asks for and reports it" {
    let scripted = ToolCallingClient {
        turns: 0,
        seen_tools: [],
    };
    let result = explain_with_tools("What matters?", [fake_summary_tool()], client = scripted);
    assert.equal(result.report, "Report: 2 features.");
    assert.equal(result.tool_calls, ["get_model_summary"]);
    assert.equal(scripted.turns, 2);
    assert.equal(result.usage.input_tokens, 30)
}

test "the user message holds the question and the system message forbids invented numbers" {
    assert.is_true(mcp_agent_user_msg("Why?").includes("Why?"));
    assert.is_true(mcp_agent_system_msg().includes("invented number"))
}

test "conversation_text keeps the order and the speaker of each message" {
    let text = conversation_text([
        ChatTurn {
            speaker: "user",
            text: "Explain row 3.",
        },
        ChatTurn {
            speaker: "assistant",
            text: "Age pushes it up.",
        },
    ]);
    assert.equal(
        text,
        "<user>\nExplain row 3.\n</user>\n<assistant>\nAge pushes it up.\n</assistant>",
    )
}

test "the chat message holds the history and the new message" {
    let message = mcp_chat_user_msg("What if income were higher?", [
        ChatTurn {
            speaker: "user",
            text: "Explain row 3.",
        },
    ]);
    assert.is_true(message.includes("Explain row 3."));
    assert.is_true(message.includes("What if income were higher?"));
    assert.is_true(mcp_chat_system_msg().includes("follow-up"))
}

test "chat_with_tools answers a follow-up with the history in the prompt" {
    let scripted = ToolCallingClient {
        turns: 0,
        seen_tools: [],
    };
    let history = [
        ChatTurn {
            speaker: "user",
            text: "Explain row 3.",
        },
    ];
    let result = chat_with_tools(
        "And row 4?",
        history,
        [fake_summary_tool()],
        client = scripted,
    );
    assert.equal(result.report, "Report: 2 features.");
    assert.equal(result.tool_calls, ["get_model_summary"]);
    let prompt = McpChat@spec("And row 4?", history).prompt();
    assert.is_true(message_at(prompt, 1).includes("Explain row 3."))
}

test "the chat message asks for rounded numbers" {
    assert.is_true(
        mcp_chat_user_msg("Q", []).includes("round them to three digits"),
    )
}

test "the report and the chat follow the tool policy for edits and constraints" {
    assert.is_true(mcp_agent_user_msg("Q").includes(mcp_tool_policy()));
    assert.is_true(mcp_chat_user_msg("Q", []).includes(mcp_tool_policy()));
    assert.is_true(mcp_tool_policy().includes("call check_constraints"));
    assert.is_true(
        mcp_tool_policy().includes("Call preview_edit with the repair"),
    )
}

test "the agent keeps the realistic values and says so" {
    //# An agent that asks for every value on its own overrides the setting of the person who started it.
    assert.is_true(mcp_tool_policy().includes("leave the minimum support out"));
    assert.is_true(
        mcp_tool_policy().includes("say in your answer that the set holds for realistic values"),
    );
    assert.is_true(
        mcp_tool_policy().includes(
            "Ask for a minimum support of 0 only if the colleague asks about rare or extreme values",
        ),
    )
}

test "the agent gives the fitted set when no set has the confidence" {
    //# The chat answered "cannot tell" while the facts held a set with a weaker guarantee.
    assert.is_true(
        mcp_tool_policy().includes(
            "give the fitted set as your answer, and say that the uncertainty of the model can break it",
        ),
    );
    assert.is_true(
        mcp_tool_policy().includes("Say that no set was found only if both are null"),
    )
}

test "the agent names one number inside the range of a plan" {
    //# A range is not a value, so the chat gave no usable answer to a question about one new value.
    assert.is_true(
        mcp_tool_policy().includes(
            "If the colleague asks for one value, name one number inside the range",
        ),
    );
    assert.is_true(
        mcp_tool_policy().includes("[20, 25), which contains 20 and not 25"),
    )
}

test "the agent counts rows with a tool and does not guess" {
    assert.is_true(
        mcp_tool_policy().includes("call get_row_counts with the conditions of the group"),
    )
}

test "the agent applies an edit only when the colleague asks for it" {
    assert.is_true(
        mcp_tool_policy().includes(
            "Call apply_edit only for a change that the colleague asked for",
        ),
    );
    assert.is_true(
        mcp_tool_policy().includes(
            "Call save_model only when the colleague asks you to save the model",
        ),
    );
    assert.is_true(
        mcp_agent_system_msg().includes("an edit changes real predictions"),
    )
}

test "the agent calls the tools that ask another language model only on request" {
    assert.is_true(
        mcp_tool_policy().includes("so call them only when the colleague asks for them"),
    )
}

test "the chat keeps the edits and can list or undo them" {
    let message = mcp_chat_user_msg("Undo that.", []);
    assert.is_true(message.includes("call list_edits"));
    assert.is_true(message.includes("call undo_edit"))
}

test "the agent reads the pair terms of each feature that matters" {
    assert.is_true(mcp_agent_system_msg().includes("a pair of features"));
    assert.is_true(
        mcp_agent_user_msg("Q").includes("also read the pair terms of that feature"),
    )
}
