// Local explanations: Python computes the facts of one prediction deterministically (ebaml.local), BAML turns each
// kind of fact into words. The three kinds are the explainability queries of Barceló et al., "Model Interpretability
// through the Lens of Computational Complexity" (arXiv:2010.12265): minimum change required, sufficient reason and
// count completions. The global explanation of the model (describe_ebm) is prepended to every prompt.

// Facts of one prediction, one JSON text per kind of explanation.
class LocalFactTexts {
    prediction: string,
    counterfactual: string,
    sufficient_reason: string,
    completions: string,
}

class LocalExplanationText {
    counterfactual: string,
    sufficient_reason: string,
    completions: string,
    usage: TokenUsage,
}

function local_system_msg(expert_description: string) -> string {
    `You are ${expert_description}. You explain individual predictions of a Generalized Additive Model (GAM). You receive an explanation of the whole model and facts about one prediction that were computed exactly from the model. State only effects, values and probabilities that appear in these facts, because the reader acts on your words and an invented number would mislead. A prediction is a class or a number. For a number, the facts name the decision as a question about the predicted value, such as "above 10", and a flip means that the value crosses the limit of the question. For a class, a flip means that another class becomes the predicted class, and "after_the_changes" names it. Answer in plain prose paragraphs, because a person reads your answer.`
}

// The guidance comes from the Audience of the Python caller (ebaml.local.audience), so a user can add an audience
// without an edit here. It tells the model how to write for the reader, and why.
function local_user_msg(
    global_explanation: string,
    prediction: string,
    question: string,
    facts: string,
    audience_guidance: string,
    dataset_description: string,
    language: string = "English",
) -> string {
    let msg = `
        <global_explanation>
        ${global_explanation}
        </global_explanation>
    `
        + "\n\n";
    if (dataset_description.length() > 0) {
        msg = msg + `<dataset_description>\n${dataset_description}\n</dataset_description>\n\n`;
    };
    msg + `
        <prediction>
        ${prediction}
        </prediction>

        <facts>
        ${facts}
        </facts>

        <audience>
        ${audience_guidance}
        </audience>

        <language>
        Write the whole answer in ${language}, because the reader reads ${language}. Keep every number exactly as the facts give it, and translate the names of inputs and categories only where the reader needs them.
        </language>

        <question>
        ${question}
        </question>
    `
}

function counterfactual_question(num_sentences: int) -> string {
    `
        Explain, in at most ${num_sentences} sentences, what would have to change for the prediction to be different.
                The facts list a set of input changes that flips the prediction (a minimum change required), and whether the flip survives the model's uncertainty.
                Name the prediction now, and then the prediction after the changes, because a reader who sees one of them alone can take it for the other.
                For each change, name the input, the value that it has now and the new value that "to" gives, because the reader can act on a change only if they know how far to go. A word such as "lower" leaves that open. If "to" is a range such as "[20, 30)", give both of its ends in words that read well after "to", such as "lower the age from 45 to a value between 20 and just below 30". If one end is infinite, give the other end, such as "to 50 or more" or "to a value below 20".
                If "is_optimal" is true, this is exact, not a guess: no smaller set of changes gives the new prediction within the limits that the facts list, because the model adds up one independent effect per input and the computation proves the size.
                If "is_optimal" is false, the facts ask for a chosen class, and the search ended at its time limit or was a fast search, so it did not prove the size. Describe the set as a set of changes that reaches that class, and keep its size out of the answer, because any word about the size reads as a claim that the facts do not make.
                If the facts give "smallest_possible_number_of_changes", no set reaches the new prediction with fewer changes than that number. When "is_optimal" is false, you may state the gap between "number_of_changes" and that number, because the gap tells this reader how far the set can be from the smallest one.
                The search considered the values that the model saw in training. If "rare_values_left_out" is true, say that only realistic alternative values were considered, because the search left out rare extreme values. If it is false, make no such statement, because the search left out no value.
                The person who reads the answer may be unable to make some changes, and the facts list those limits. If the facts give "features_kept_unchanged", the search left those inputs as they are, because the person cannot change them: say so, and limit every claim about the smallest set, or about no change being possible, to changes of the other inputs. If the facts give "allowed_values", each listed input could move only to the values that the key describes: say that the result holds within those values. If neither key is present, the search had no such limits, so make no statement about limits.
                If the facts give "missing_value_codes", each listed value of an input means that no record exists, and it is not a quantity. The search moved no input to such a value, because a person cannot choose to have no record. If "from" is one of these values, say that the input has no record now, and leave out the code, because the reader would take it for a real value.
                If "accepted_by_bags" is true, the search accepted only plans that also flip versions of the model trained on parts of the data. Say that this makes it more likely that the plan still works after the model is trained again, and that it is an estimate and no guarantee, because a new model can differ from all of these versions. Limit every claim about the smallest set, the cheapest plan, or about no change being possible, to plans that these versions accept, because a smaller change can flip the model itself. If the key is absent, make no statement about a model that is trained again.
                If the facts give "costs_of_the_changes", each change had a cost, as that key describes, and the search looked for the cheapest plan, not for the fewest changes. Then read "is_optimal" as "is the cheapest plan": call the plan the cheapest one under the difficulties that were given only when it is true, and never call it the fewest changes, because a cheaper plan can have more changes. Say that the difficulties are assumptions, because the plan is only as good as they are: when the key says that a language model proposed them, say that they are guesses that the reader should check, and otherwise that the user gave them. If the key is absent, every change cost the same, so the cheapest plan is the plan with the fewest changes.
                If the facts give "max_changes", the search allowed at most that many changes: limit every claim about the plan, or about no plan being possible, to plans with at most that many changes.
                If the facts give "other_plans", the reader asked for several plans. Present them as alternatives after the first plan, in their order, because each one is at least as costly as the one before it. Each other plan uses none of the changes of the earlier plans, though it can move an input of an earlier plan to another value. Call an other plan the cheapest one without the changes of the earlier plans only when its "is_cheapest_without_the_changes_of_earlier_plans" is true, and never call it the cheapest plan overall, because the first plan is.
                If "flip_possible" is true, and "asked_for_a_flip_even_if_the_model_is_somewhat_off" is true or "asked_for_a_flip_at_confidence" is above 0, the flip holds even if the effects of the changed features are at the unfavourable edge of their confidence interval, and you may say so. Limit that statement to the changed features, because the effects of the other inputs are taken as the model fitted them. If the key is false or 0, every effect is taken as fitted, so make no statement about the model's uncertainty, because the facts support none.
                Suggest only the changes that the facts list, because they are the only ones that the model supports.
                If "flip_possible" is false, say that the search found no change that flips the prediction among the values that it considered: within the realistic values when "rare_values_left_out" is true, and within the values seen in training otherwise. The search covered only those values, so the facts make no claim about other values. When the confidence key is true or above 0, the search asked for a flip that survives the uncertainty of the changed features, so a change that flips the prediction only with the effects as fitted is outside this result.
    `
}

function sufficient_reason_question(num_sentences: int) -> string {
    `
        Explain, in at most ${num_sentences} sentences, which inputs are enough to settle the prediction.
                The facts list a set of inputs (a sufficient reason) that fixes the prediction whatever the other inputs are. State clearly that the remaining inputs cannot change the outcome within the values that the guarantee covers, and name the inputs of "features_not_needed", because the reader wants to know which inputs do not matter.
                If "is_optimal" is true, this is exact: no smaller set of inputs guarantees the outcome, because the model adds up one independent effect per input and the computation proves the size.
                If "is_optimal" is false, the search ended at its time limit or was a fast search, so it did not prove the size. Call the set a set of inputs that is enough, and keep its size out of the answer, because any word about the size reads as a claim that the facts do not make.
                If the facts give "smallest_possible_number_of_features", no set with fewer inputs than that number guarantees the outcome. When "is_optimal" is false, you may state the gap between the number of listed inputs and that number, because the gap tells this reader how far the set can be from the smallest one.
                The guarantee covers the values of the other inputs that the model saw in training. If "rare_values_left_out" is true, say that it covers every realistic value of the other inputs, because rare extreme values are left out. If it is false, it covers every value seen in training, so make no statement about rare values.
                If "exists" is true, and "asked_for_a_guarantee_even_if_the_model_is_somewhat_off" is true or "asked_for_a_guarantee_at_confidence" is above 0, the guarantee holds even when the model's effects are at the unfavourable edge of their confidence interval, and you may say so. If the key is false or 0, every effect is taken as the model fitted it, so make no statement about the model's uncertainty, because the facts support none.
                Present it as a statement about this model, not about the real world.
                If "exists" is false, say first that the search found no set of inputs that settles the prediction under the conditions that it asked for, and add that this result does not show that each single input is needed. When the key about the guarantee is true or above 0, the search asked for a set that holds despite the model's uncertainty, so a set that settles the prediction only with the effects as fitted is outside this result: name that condition.
                If the facts then give "fitted_sufficient_reason", its "features" settle the prediction for the model as it was fitted. Say it after the first statement, name its inputs and its "features_not_needed", and say that the model's uncertainty can change this result, because the reader must not take it for a guarantee that survives the uncertainty. Read its "is_optimal" and "smallest_possible_number_of_features" as above.
    `
}

function completions_question(num_sentences: int) -> string {
    `
        Explain, in at most ${num_sentences} sentences, how certain the outcome is as the inputs become known.
                The facts give the share of people who would get the same prediction when only the first inputs are known and the rest are unknown (count completions).
                Describe how that share changes from step to step, and say so when it falls, because learning more inputs can lower the share and a sample adds noise. Name the inputs that make the biggest difference.
                Unlike the other two explanations, these shares are estimates from a random sample that treats the unknown inputs as independent and distributed as in the training data. Describe them as approximate, because they are not guarantees.
                The facts give the size of the sample, as the word "sample_size" or as "number_of_samples". When the word is "small", or the number is below 1000, say that the shares are rough, because a small sample adds much noise.
    `
}

function LocalCounterfactual(
    global_explanation: string,
    facts: LocalFactTexts,
    audience_guidance: string,
    num_sentences: int,
    opts: GraphPromptOptions,
    language: string = "English",
) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${local_system_msg(opts.expert_description)}
        ${role("user")}
        ${local_user_msg(global_explanation, facts.prediction, counterfactual_question(num_sentences), facts.counterfactual, audience_guidance, opts.dataset_description, language = language)}
    `
}

function LocalSufficientReason(
    global_explanation: string,
    facts: LocalFactTexts,
    audience_guidance: string,
    num_sentences: int,
    opts: GraphPromptOptions,
    language: string = "English",
) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${local_system_msg(opts.expert_description)}
        ${role("user")}
        ${local_user_msg(global_explanation, facts.prediction, sufficient_reason_question(num_sentences), facts.sufficient_reason, audience_guidance, opts.dataset_description, language = language)}
    `
}

function LocalCompletions(
    global_explanation: string,
    facts: LocalFactTexts,
    audience_guidance: string,
    num_sentences: int,
    opts: GraphPromptOptions,
    language: string = "English",
) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${local_system_msg(opts.expert_description)}
        ${role("user")}
        ${local_user_msg(global_explanation, facts.prediction, completions_question(num_sentences), facts.completions, audience_guidance, opts.dataset_description, language = language)}
    `
}

// Entry point called from Python: the three explanations are independent, so they run concurrently.
function explain_local(
    global_explanation: string,
    facts: LocalFactTexts,
    audience_guidance: string,
    num_sentences: int,
    opts: GraphPromptOptions,
    language: string = "English",
    client: ai.Client? = null,
    model: ModelSpec? = null,
) -> LocalExplanationText {
    let selected = select_client(client, model, short_defaults());
    let counterfactual = spawn {
        run_counted(
            LocalCounterfactual@spec(
                global_explanation,
                facts,
                audience_guidance,
                num_sentences,
                opts,
                language = language,
            ),
            client = selected,
        )
    };
    let sufficient = spawn {
        run_counted(
            LocalSufficientReason@spec(
                global_explanation,
                facts,
                audience_guidance,
                num_sentences,
                opts,
                language = language,
            ),
            client = selected,
        )
    };
    let completions = spawn {
        run_counted(
            LocalCompletions@spec(
                global_explanation,
                facts,
                audience_guidance,
                num_sentences,
                opts,
                language = language,
            ),
            client = selected,
        )
    };
    let done = await baml.future.all([counterfactual, sufficient, completions]);
    LocalExplanationText {
        counterfactual: done[0].text,
        sufficient_reason: done[1].text,
        completions: done[2].text,
        usage: add_usage(add_usage(done[0].usage, done[1].usage), done[2].usage),
    }
}

// Python checks each explanation against its facts (ebaml.local.text_checks). A text that leaves out the target of a
// change, or that shows a key of the facts, comes back here once with the corrections that it needs.
function revision_user_msg(
    facts: string,
    text: string,
    corrections: string[],
    audience_guidance: string,
    num_sentences: int,
    language: string = "English",
) -> string {
    `
        <facts>
        ${facts}
        </facts>

        <audience>
        ${audience_guidance}
        </audience>

        <draft>
        ${text}
        </draft>

        <corrections>
        ${corrections.join("\n")}
        </corrections>

        <instructions>
        The draft explains the facts, and a check found that it needs the corrections above. Rewrite the draft so that it follows every correction. Give each number exactly as the correction gives it, because the person acts on these numbers. Keep the other statements of the draft as they are, because they agree with the facts. Write at most ${num_sentences} sentences, and let the corrections use the space of less important statements. Write the whole answer in ${language}. Reply with the new text alone, because the person reads your reply in place of the draft.
        </instructions>
    `
}

function LocalRevision(
    facts: string,
    text: string,
    corrections: string[],
    audience_guidance: string,
    num_sentences: int,
    opts: GraphPromptOptions,
    language: string = "English",
) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${local_system_msg(opts.expert_description)}
        ${role("user")}
        ${revision_user_msg(facts, text, corrections, audience_guidance, num_sentences, language = language)}
    `
}

// Entry point called from Python: one more turn for one explanation.
function revise_local(
    facts: string,
    text: string,
    corrections: string[],
    audience_guidance: string,
    num_sentences: int,
    opts: GraphPromptOptions,
    language: string = "English",
    client: ai.Client? = null,
    model: ModelSpec? = null,
) -> Counted {
    run_counted(
        LocalRevision@spec(
            facts,
            text,
            corrections,
            audience_guidance,
            num_sentences,
            opts,
            language = language,
        ),
        client = select_client(client, model, short_defaults()),
    )
}
