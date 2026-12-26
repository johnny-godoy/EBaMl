// Offline tests of local_explanations.baml: the prompts of the three kinds of local explanation, and how explain_local routes their answers.

test "local_user_msg prepends the global explanation and puts in the guidance of the audience" {
    let plain = local_user_msg("GLOBAL", "PRED", "QUESTION", "FACTS", "GUIDANCE", "");
    assert.is_true(plain.includes("GLOBAL"));
    assert.is_true(plain.includes("FACTS"));
    assert.is_true(plain.includes("<audience>"));
    assert.is_true(plain.includes("GUIDANCE"));
    assert.is_true(!plain.includes("<dataset_description>"));

    let described = local_user_msg(
        "GLOBAL",
        "PRED",
        "QUESTION",
        "FACTS",
        "GUIDANCE",
        "A bank dataset",
    );
    assert.is_true(described.includes("A bank dataset"))
}

test "local_user_msg tells the model to write in the language" {
    assert.is_true(
        local_user_msg("GLOBAL", "PRED", "QUESTION", "FACTS", "GUIDANCE", "")
            .includes("Write the whole answer in English"),
    );
    assert.is_true(
        local_user_msg(
            "GLOBAL",
            "PRED",
            "QUESTION",
            "FACTS",
            "GUIDANCE",
            "",
            language = "German",
        )
        .includes("Write the whole answer in German"),
    )
}

test "explain_local makes three calls and sums usage" {
    let scripted = ScriptedClient { calls: 0 };
    let facts = LocalFactTexts {
        prediction: "P",
        counterfactual: "C",
        sufficient_reason: "S",
        completions: "K",
    };
    let result = explain_local(
        "GLOBAL",
        facts,
        "GUIDANCE",
        5,
        default_graph_options(),
        client = scripted,
    );
    assert.equal(scripted.calls, 3);
    assert.equal(result.counterfactual, "R");
    assert.equal(result.sufficient_reason, "R");
    assert.equal(result.completions, "R");
    assert.equal(result.usage.input_tokens, 30);
    assert.equal(result.usage.output_tokens, 15)
}

test "local_system_msg names the expert and forbids invented facts" {
    let msg = local_system_msg("a credit risk analyst");
    assert.is_true(msg.includes("You are a credit risk analyst."));
    assert.is_true(msg.includes("invented number"));
    assert.is_true(msg.includes("a question about the predicted value"));
    assert.is_true(msg.includes("another class becomes the predicted class"))
}

test "local_user_msg orders the global explanation, dataset, prediction, facts, guidance and question" {
    let msg = local_user_msg("GLOBAL", "PRED", "QUESTION", "FACTS", "GUIDANCE", "DATASET");
    let positions = [
        position_of(msg, "GLOBAL"),
        position_of(msg, "DATASET"),
        position_of(msg, "PRED"),
        position_of(msg, "FACTS"),
        position_of(msg, "GUIDANCE"),
        position_of(msg, "QUESTION"),
    ];
    assert.is_true(positions[0] >= 0);
    assert.is_true(positions[0] < positions[1]);
    assert.is_true(positions[1] < positions[2]);
    assert.is_true(positions[2] < positions[3]);
    assert.is_true(positions[3] < positions[4]);
    assert.is_true(positions[4] < positions[5])
}

test "question functions state the sentence limit and their own query" {
    assert.is_true(counterfactual_question(3).includes("at most 3 sentences"));
    assert.is_true(
        counterfactual_question(3).includes("minimum change required"),
    );
    assert.is_true(counterfactual_question(3).includes("is_optimal"));
    assert.is_true(
        counterfactual_question(3).includes("keep its size out of the answer"),
    );
    assert.is_true(
        sufficient_reason_question(4).includes("at most 4 sentences"),
    );
    assert.is_true(sufficient_reason_question(4).includes("sufficient reason"));
    assert.is_true(
        sufficient_reason_question(4).includes("name the inputs of \"features_not_needed\""),
    );
    assert.is_true(sufficient_reason_question(4).includes("is_optimal"));
    assert.is_true(
        sufficient_reason_question(4).includes("keep its size out of the answer"),
    );
    assert.is_true(completions_question(6).includes("at most 6 sentences"));
    assert.is_true(completions_question(6).includes("count completions"))
}

test "the questions explain the lower bound and why a set is not proved smallest" {
    assert.is_true(
        counterfactual_question(3).includes("smallest_possible_number_of_changes"),
    );
    assert.is_true(
        counterfactual_question(3).includes("ended at its time limit or was a fast search"),
    );
    assert.is_true(counterfactual_question(3).includes("you may state the gap"));
    assert.is_true(
        sufficient_reason_question(3).includes("smallest_possible_number_of_features"),
    );
    assert.is_true(
        sufficient_reason_question(3).includes("did not prove the size"),
    );
    assert.is_true(
        sufficient_reason_question(3).includes("you may state the gap"),
    )
}

test "the questions make no claim that the facts do not support" {
    // A failed search is not a proof: the counterfactual search covers realistic values only.
    assert.is_true(
        counterfactual_question(3).includes("within the realistic values"),
    );
    assert.is_true(
        !counterfactual_question(3).includes("cannot be changed by altering"),
    );
    assert.is_true(
        sufficient_reason_question(3).includes("found no set of inputs"),
    );
    assert.is_true(
        !sufficient_reason_question(3).includes("every input matters"),
    );
    // Completion shares are estimates and can fall as inputs become known.
    assert.is_true(completions_question(3).includes("when it falls"));
    assert.is_true(!completions_question(3).includes("how that share grows"))
}

test "the questions state a condition of the facts only through its key" {
    // Each condition depends on an option, so a fixed sentence about it is false for some option value.
    let counterfactual = counterfactual_question(3);
    let sufficient = sufficient_reason_question(3);
    let completions = completions_question(3);
    // confidence_level=0 moves no score
    assert.is_true(counterfactual.includes(
        "\"asked_for_a_flip_even_if_the_model_is_somewhat_off\" is true",
    ));
    assert.is_true(
        counterfactual.includes("\"asked_for_a_flip_at_confidence\" is above 0"),
    );
    assert.is_true(sufficient.includes(
        "\"asked_for_a_guarantee_even_if_the_model_is_somewhat_off\" is true",
    ));
    assert.is_true(
        sufficient.includes("\"asked_for_a_guarantee_at_confidence\" is above 0"),
    );
    for (let question in [counterfactual, sufficient]) {
        assert.is_true(
            question.includes("make no statement about the model's uncertainty"),
        );
        // min_support=0 leaves out no value
        assert.is_true(question.includes("If \"rare_values_left_out\" is true"));
        assert.is_true(!question.includes("(rare extreme values are left out)"))
    }
    // only the changed features of a counterfactual move by their uncertainty
    assert.is_true(
        counterfactual.includes("the effects of the changed features"),
    );
    assert.is_true(
        !counterfactual.includes("holds even if the model's effects"),
    );
    // n_samples accepts any count
    assert.is_true(completions.includes("\"sample_size\""));
    assert.is_true(completions.includes("\"number_of_samples\""));
    assert.is_true(!completions.includes("a large random sample"));
    assert.is_true(!completions.includes("gets more certain"))
}

test "the counterfactual names the limits of the person only through their keys" {
    // Immutable features and allowed values narrow the search, so "smallest" and "no change" hold only within them.
    let counterfactual = counterfactual_question(3);
    assert.is_true(
        counterfactual.includes("If the facts give \"features_kept_unchanged\""),
    );
    assert.is_true(
        counterfactual.includes("If the facts give \"allowed_values\""),
    );
    assert.is_true(
        counterfactual.includes("limit every claim about the smallest set"),
    );
    assert.is_true(
        counterfactual.includes("within the limits that the facts list"),
    );
    // with no limits, the answer states none
    assert.is_true(counterfactual.includes("make no statement about limits"))
}

test "the counterfactual reads a code of a missing value as no record" {
    // A plan moved "months since the last inquiry" to [-8, -7.5), where -8 stands for "no record".
    let question = counterfactual_question(3);
    assert.is_true(
        question.includes("If the facts give \"missing_value_codes\""),
    );
    assert.is_true(question.includes(
        "say that the input has no record now, and leave out the code",
    ))
}

test "the counterfactual calls the acceptance of the bags an estimate" {
    // The bags of the EBM are samples of a new fit, so they promise nothing about it.
    let question = counterfactual_question(3);
    assert.is_true(question.includes("If \"accepted_by_bags\" is true"));
    assert.is_true(question.includes("an estimate and no guarantee"));
    // a plan that the bags accept is not the smallest one for the model alone
    assert.is_true(question.includes("to plans that these versions accept"))
}

test "the counterfactual calls a plan the cheapest only under the costs of its key" {
    // With costs, the plan is the cheapest and may have more changes than the smallest set.
    let counterfactual = counterfactual_question(3);
    assert.is_true(
        counterfactual.includes("If the facts give \"costs_of_the_changes\""),
    );
    assert.is_true(counterfactual.includes("never call it the fewest changes"));
    assert.is_true(counterfactual.includes("the difficulties are assumptions"));
    // a difficulty that a language model proposed is a guess, and the answer says so
    assert.is_true(counterfactual.includes("a language model proposed them"));
    assert.is_true(counterfactual.includes("If the facts give \"max_changes\""))
}

test "the counterfactual presents other plans as alternatives with their own claim" {
    // Plan k + 1 is the cheapest only without the changes of the earlier plans, never the cheapest overall.
    let counterfactual = counterfactual_question(3);
    assert.is_true(counterfactual.includes("If the facts give \"other_plans\""));
    assert.is_true(counterfactual.includes(
        "\"is_cheapest_without_the_changes_of_earlier_plans\" is true",
    ));
    assert.is_true(
        counterfactual.includes("never call it the cheapest plan overall"),
    )
}

test "the counterfactual names the target value of each change" {
    // The LLM wrote "Glucose would have to be lowered from 138" and left out the target "[59, 61.5)", so nobody could
    // follow the advice.
    let question = counterfactual_question(3);
    assert.is_true(question.includes(
        "name the input, the value that it has now and the new value that \"to\" gives",
    ));
    assert.is_true(question.includes("give both of its ends"));
    //# The example was "from 20 to just below 30", so texts said "from 45 to from 20 to just below 30".
    assert.is_true(
        question.includes("from 45 to a value between 20 and just below 30"),
    );
    assert.is_true(!question.includes("from 20 to just below 30"));
    assert.is_true(question.includes(
        "the prediction now, and then the prediction after the changes",
    ))
}

test "a missing sufficient reason names the uncertainty that the search asked for" {
    // The default search asks for a set that survives the uncertainty, so "no set" alone claims too much.
    let question = sufficient_reason_question(3);
    assert.is_true(question.includes(
        "a set that settles the prediction only with the effects as fitted",
    ))
}

test "a reason of the fitted model is not presented as the one that the search asked for" {
    // Contracts 2 and 7: the weaker result has its own key, and the answer says what can break it.
    let question = sufficient_reason_question(3);
    assert.is_true(question.includes(
        "If \"exists\" is false, say first that the search found no set",
    ));
    assert.is_true(
        question.includes("If the facts then give \"fitted_sufficient_reason\""),
    );
    assert.is_true(
        question.includes("the model's uncertainty can change this result"),
    );
    // the claim about the uncertainty needs a reason that exists at the asked confidence
    assert.is_true(question.includes(
        "If \"exists\" is true, and \"asked_for_a_guarantee_even_if_the_model_is_somewhat_off\" is true",
    ))
}

test "each local function gets its own facts, question and system role" {
    let facts = LocalFactTexts {
        prediction: "PRED-FACT",
        counterfactual: "CF-FACT",
        sufficient_reason: "SR-FACT",
        completions: "CO-FACT",
    };
    let opts = GraphPromptOptions {
        ...default_graph_options(),
        expert_description: "an EXPERT",
    };

    let cf = LocalCounterfactual@spec("GLOBAL", facts, "GUIDANCE", 3, opts)
        .prompt()
        .text();
    let sr = LocalSufficientReason@spec("GLOBAL", facts, "GUIDANCE", 4, opts)
        .prompt()
        .text();
    let co = LocalCompletions@spec("GLOBAL", facts, "GUIDANCE", 6, opts)
        .prompt()
        .text();

    for (let prompt in [cf, sr, co]) {
        assert.is_true(prompt.includes("You are an EXPERT."));
        assert.is_true(prompt.includes("GLOBAL"));
        assert.is_true(prompt.includes("PRED-FACT"))
    }

    assert.is_true(
        cf.includes("CF-FACT")
            && cf.includes("at most 3 sentences")
            && cf.includes("minimum change required"),
    );
    assert.is_true(!cf.includes("SR-FACT") && !cf.includes("CO-FACT"));
    assert.is_true(
        sr.includes("SR-FACT")
            && sr.includes("at most 4 sentences")
            && sr.includes("sufficient reason"),
    );
    assert.is_true(!sr.includes("CF-FACT") && !sr.includes("CO-FACT"));
    assert.is_true(
        co.includes("CO-FACT")
            && co.includes("at most 6 sentences")
            && co.includes("count completions"),
    );
    assert.is_true(!co.includes("CF-FACT") && !co.includes("SR-FACT"))
}

test "explain_local routes each answer to its own field" {
    let facts = LocalFactTexts {
        prediction: "PRED-FACT",
        counterfactual: "CF-FACT",
        sufficient_reason: "SR-FACT",
        completions: "CO-FACT",
    };
    let result = explain_local(
        "GLOBAL",
        facts,
        "GUIDANCE",
        5,
        default_graph_options(),
        client = EchoClient {},
    );
    assert.is_true(result.counterfactual.includes("CF-FACT"));
    assert.is_true(
        !result.counterfactual.includes("SR-FACT") && !result.counterfactual.includes("CO-FACT"),
    );
    assert.is_true(result.sufficient_reason.includes("SR-FACT"));
    assert.is_true(
        !result.sufficient_reason.includes("CF-FACT")
            && !result.sufficient_reason.includes("CO-FACT"),
    );
    assert.is_true(result.completions.includes("CO-FACT"));
    assert.is_true(
        !result.completions.includes("CF-FACT") && !result.completions.includes("SR-FACT"),
    );
    assert.is_true(result.completions.includes("data scientist"));
    assert.equal(result.usage.input_tokens, 3);
    assert.equal(result.usage.output_tokens, 3)
}

test "a revision gets the draft, the facts and each correction" {
    // The LLM wrote "Glucose would have to be lowered from 138" and left out the target "[59, 61.5)".
    let message = revision_user_msg(
        "FACTS",
        "DRAFT",
        ["CORRECTION-1", "CORRECTION-2"],
        "GUIDANCE",
        4,
        language = "German",
    );
    assert.is_true(
        message.includes("FACTS") && message.includes("DRAFT") && message.includes("GUIDANCE"),
    );
    assert.is_true(message.includes("CORRECTION-1\nCORRECTION-2"));
    assert.is_true(message.includes("at most 4 sentences"));
    assert.is_true(message.includes("Write the whole answer in German"))
}

test "revise_local sends one request with the revision prompt" {
    let result = revise_local(
        "FACTS",
        "DRAFT",
        ["CORRECTION"],
        "GUIDANCE",
        5,
        default_graph_options(),
        client = EchoClient {},
    );
    assert.is_true(
        result.text.includes("CORRECTION") && result.text.includes("DRAFT"),
    );
    assert.is_true(result.text.includes("data scientist"));
    assert.equal(result.usage.input_tokens, 1)
}
