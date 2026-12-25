// Live prompt tests: real requests to the default Router clients, so they need a real OPENROUTER_API_KEY.
// They check properties that a good answer must have (no model numbers for a layperson, a sentence limit, the
// requested answer format), not exact wording, because the free router is not deterministic. Each test logs the reply
// of the model. If a test fails, read the reply and rerun the test before you change a prompt, because one failure can
// be noise. Offline runs exclude them: `baml test -x root::Live`.

// Number of sentences in `text`: a run of closing punctuation followed by a space or the end of the text ends a sentence.
// The period of a decimal (0.62) and the abbreviations "e.g." and "i.e." do not end a sentence.
function count_sentences(text: string) -> int {
    let ends = baml.regex
        .new("[.!?]+[\"')\\]]*(\\s|$)")
        .match_all(text.trim())
        .length();
    let abbreviations = baml.regex
        .new("(?i)\\b(e\\.g|i\\.e)\\.\\s")
        .match_all(text)
        .length();
    ends - abbreviations
}

// True when one clause of `text` holds both `figure` and a word for the denial of the loan. A clause ends at a comma, a
// semicolon or the end of a sentence. The probability of the class after the flip (0.82 for "loan approved") read as
// the probability of a denial is the error this catches.
function ties_figure_to_denial(text: string, figure: string) -> bool {
    let denial = baml.regex.new("(?i)\\bdeni");
    for (let clause in baml.regex.new("[,;]|[.!?](\\s|$)").split(text)) {
        if (clause.includes(figure) && denial.has_match(clause)) {
            return true;
        }
    }
    false
}

testset "PromptChecks" {
    test "decimals_of: lists the decimal numbers with their sign, and no whole number" {
        assert.equal(decimals_of("about 0.8 at age 30, and -0.6 after 50"), [
            "0.8",
            "-0.6",
        ])
    }

    test "quotes_only_numbers_of: compares values, so a trailing zero still quotes the graph" {
        let graph = "Means: [0.3, -0.4, 0.302]";
        assert.is_true(
            quotes_only_numbers_of("adds about +0.30 and subtracts about 0.40", graph),
        );
        assert.is_true(quotes_only_numbers_of("falls to -0.4", graph));
        assert.is_true(quotes_only_numbers_of("no numbers at all", graph))
    }

    test "quotes_only_numbers_of: rejects a value or a sign that the graph does not hold" {
        let graph = "Means: [0.3, -0.4, 0.302]";
        assert.is_true(!quotes_only_numbers_of("adds 0.31", graph));
        assert.is_true(!quotes_only_numbers_of("falls to -0.3", graph));
        assert.is_true(!quotes_only_numbers_of("about 0.30 and 0.5", graph))
    }

    test "marks_numbers_as_estimates: a number read from a picture needs a word of estimate" {
        assert.is_true(
            !marks_numbers_as_estimates("The score is 0.8 for young people."),
        );
        assert.is_true(
            marks_numbers_as_estimates("The score is roughly 0.8 for young people."),
        );
        assert.is_true(marks_numbers_as_estimates("The score falls with age."))
    }

    test "count_sentences: the period of a decimal does not end a sentence" {
        assert.equal(count_sentences("The debt ratio is 0.62. Income is low."), 2)
    }

    test "count_sentences: an abbreviation does not end a sentence" {
        assert.equal(
            count_sentences(
                "Young people, e.g. those under 30, score higher. Older people score lower!",
            ),
            2,
        )
    }

    test "count_sentences: a closing quote or bracket after the end counts once" {
        assert.equal(
            count_sentences("He said \"no.\" Then (later.) she left..."),
            3,
        )
    }

    test "count_sentences: text with no closing punctuation has no sentence end" {
        assert.equal(count_sentences("Income matters most"), 0);
        assert.equal(count_sentences(""), 0)
    }

    test "ties_figure_to_denial: catches the probability of the new class read as a denial" {
        // the reply of a live run with the facts of the counterfactual in separate keys
        assert.is_true(ties_figure_to_denial(
            "subtracting 2.91 log-odds from the model and reducing the denial probability to 0.82 (95% CI [0.74, 0.89]).",
            "0.82",
        ));
        assert.is_true(
            ties_figure_to_denial("a 0.82 chance of being denied", "0.82"),
        )
    }

    test "ties_figure_to_denial: accepts the probability given to the new class" {
        assert.is_true(
            !ties_figure_to_denial(
                "The loan would be approved with probability 0.82, so the denial is overturned.",
                "0.82",
            ),
        );
        assert.is_true(
            !ties_figure_to_denial(
                "The prediction flips to loan approved (probability 0.82).",
                "0.82",
            ),
        )
    }
}

// The guidance of the two built-in audiences. A test in tests/unit/ebaml/local/test_audience.py checks that these texts
// equal Layperson.guidance() and DataScientist.guidance(), so the live tests run the prompts that users get.
function live_layperson_guidance() -> string {
    "The reader is not technical and knows no statistics, so write in everyday words. Express strength and likelihood in plain words such as 'strongly', 'slightly', 'very likely' or 'about as likely as not'. The only numbers to mention are values of the inputs: the value that the person has (for example their age), and the new value that each change asks for. Model numbers (scores, log-odds, probabilities, percentages, confidence intervals, standard deviations) mean nothing to this reader. The predicted value of a number prediction and the limits of the question are not model numbers: quote them as the facts give them, because the reader asked about them."
}

function live_data_scientist_guidance() -> string {
    "The reader is a data scientist, so be precise. Quote the scores, the probabilities or predicted values, and the confidence intervals from the facts. Say how uncertain a statement is when the facts show wide confidence intervals."
}

// The facts of one loan prediction, as ebaml.local.fact_text.facts_to_texts renders them for each audience. A layperson
// gets words in place of the model numbers, so the layperson prompts see no score, probability or share.
function live_layperson_facts() -> LocalFactTexts {
    LocalFactTexts {
        prediction: `{"predicted_class": "loan denied", "contributions_largest_first": [{"feature": "income", "value": "[1.8e+04, 2.4e+04)", "effect": "strongly towards this prediction"}, {"feature": "debt_ratio", "value": "[0.55, 0.7)", "effect": "moderately towards this prediction"}, {"feature": "age", "value": "[35, 42)", "effect": "slightly towards this prediction"}], "likelihood": "very likely"}`,
        counterfactual: `{"flip_possible": true, "changes": [{"feature": "income", "from": "[1.8e+04, 2.4e+04)", "to": "[4.5e+04, 5e+04)"}], "number_of_changes": 1, "is_optimal": true, "after_the_changes": {"predicted_class": "loan approved", "likelihood": "very likely"}, "asked_for_a_flip_even_if_the_model_is_somewhat_off": true, "rare_values_left_out": true}`,
        sufficient_reason: `{"exists": true, "features": ["income", "debt_ratio"], "features_not_needed": ["age"], "asked_for_a_guarantee_even_if_the_model_is_somewhat_off": true, "rare_values_left_out": true}`,
        completions: `{"steps": [{"known_features": ["income"], "share_with_same_prediction": "likely"}, {"known_features": ["income", "debt_ratio"], "share_with_same_prediction": "almost certain"}], "sample_size": "large"}`,
    }
}

function live_data_scientist_facts() -> LocalFactTexts {
    LocalFactTexts {
        prediction: `{"predicted_class": "loan denied", "contributions_largest_first": [{"feature": "income", "value": "[1.8e+04, 2.4e+04)", "score": 1.12, "std": 0.15}, {"feature": "debt_ratio", "value": "[0.55, 0.7)", "score": 0.31, "std": 0.08}, {"feature": "age", "value": "[35, 42)", "score": 0.04, "std": 0.03}], "probability": 0.83, "confidence_interval": [0.74, 0.89], "confidence_level": 0.95, "logit": 1.37}`,
        counterfactual: `{"flip_possible": true, "changes": [{"feature": "income", "from": "[1.8e+04, 2.4e+04)", "to": "[4.5e+04, 5e+04)", "score_change": -2.91}], "number_of_changes": 1, "is_optimal": true, "after_the_changes": {"predicted_class": "loan approved", "probability": 0.82}, "asked_for_a_flip_at_confidence": 0.95, "rare_values_left_out": true, "min_support": 0.01}`,
        sufficient_reason: `{"exists": true, "features": ["income", "debt_ratio"], "features_not_needed": ["age"], "guaranteed_margin_logit": 0.42, "asked_for_a_guarantee_at_confidence": 0.95, "rare_values_left_out": true, "min_support": 0.01}`,
        completions: `{"steps": [{"known_features": ["income"], "share_with_same_prediction": 0.71}, {"known_features": ["income", "debt_ratio"], "share_with_same_prediction": 1.0}], "number_of_samples": 10000}`,
    }
}

// The facts of one prediction of a regressor, for a layperson: the decision is a question about the predicted value.
function live_regressor_facts() -> LocalFactTexts {
    LocalFactTexts {
        prediction: `{"decision": "above 250000", "contributions_largest_first": [{"feature": "living_area", "value": "[160, 190)", "effect": "strongly towards this prediction"}, {"feature": "age_of_house", "value": "[5, 10)", "effect": "slightly towards this prediction"}], "predicted_value": 312000.0}`,
        counterfactual: `{"flip_possible": true, "changes": [{"feature": "living_area", "from": "[160, 190)", "to": "[60, 80)"}], "number_of_changes": 1, "is_optimal": true, "after_the_changes": {"decision": "at most 250000", "predicted_value": 198000.0}, "asked_for_a_flip_even_if_the_model_is_somewhat_off": true, "rare_values_left_out": true}`,
        sufficient_reason: `{"exists": true, "features": ["living_area"], "features_not_needed": ["age_of_house"], "asked_for_a_guarantee_even_if_the_model_is_somewhat_off": true, "rare_values_left_out": true}`,
        completions: `{"steps": [{"known_features": ["living_area"], "share_with_same_prediction": "almost certain"}], "sample_size": "large"}`,
    }
}

// The facts of one prediction of a multiclass classifier, for a layperson: the counterfactual asks for a chosen class, and
// the search did not prove that its set is the smallest.
function live_multiclass_facts() -> LocalFactTexts {
    LocalFactTexts {
        prediction: `{"predicted_class": "standard plan", "contributions_largest_first": [{"feature": "monthly_usage", "value": "[20, 30)", "effect": "strongly towards this prediction"}, {"feature": "contract_length", "value": "[1, 2)", "effect": "slightly towards this prediction"}], "likelihood": "likely"}`,
        counterfactual: `{"flip_possible": true, "changes": [{"feature": "monthly_usage", "from": "[20, 30)", "to": "[90, 100)"}], "number_of_changes": 1, "is_optimal": false, "after_the_changes": {"predicted_class": "premium plan", "likelihood": "very likely"}, "asked_for_a_flip_even_if_the_model_is_somewhat_off": true, "rare_values_left_out": true}`,
        sufficient_reason: `{"exists": true, "features": ["monthly_usage"], "is_optimal": true, "features_not_needed": ["contract_length"], "asked_for_a_guarantee_even_if_the_model_is_somewhat_off": true, "rare_values_left_out": true}`,
        completions: `{"steps": [{"known_features": ["monthly_usage"], "share_with_same_prediction": "very likely"}], "sample_size": "large"}`,
    }
}

// Prints the reply of a live test. An assertion reports only "expected true", so the log is how a failed run shows
// whether the model or the check is wrong.
function log_reply(reply: string) -> null {
    log.info({ "reply": reply }, event_name = "live_reply")
}

// The age graph of the vision tests: its text, and its PNG in baml_src/tests/live/age_graph.png. The PNG is the image
// that `graph_png` draws of this graph, with the score axis "change of the log-odds of default".
const LIVE_AGE_GRAPH_TEXT = "Feature Name: age\nFeature Type: continuous\nMeans: {\"(18.0, 30.0)\": 0.8, \"(30.0, 50.0)\": 0.0, \"(50.0, 90.0)\": -0.6}\nLower Bounds (95%-Confidence Interval): {\"(18.0, 30.0)\": 0.702, \"(30.0, 50.0)\": -0.098, \"(50.0, 90.0)\": -0.796}\nUpper Bounds (95%-Confidence Interval): {\"(18.0, 30.0)\": 0.898, \"(30.0, 50.0)\": 0.098, \"(50.0, 90.0)\": -0.404}";

function live_age_graph_png() -> string {
    baml.media.Image.from_file("baml_src/tests/live/age_graph.png", "image/png").base64()
}

// The pair term of the pair tests: its text, and its heat map in baml_src/tests/live/age_income_pair.png. The PNG is the
// image that `pair_graph_png` draws of this graph, with the score axis "change of the log-odds of default". The sign of
// the effect of income flips with age: a high income lowers the score of the young and raises the score of the old.
const LIVE_PAIR_GRAPH_TEXT = "Term Name: age & income\nRow Feature Name: age\nRow Feature Type: continuous\nColumn Feature Name: income\nColumn Feature Type: continuous\nColumns: [\"(0.0, 50000.0)\", \"(50000.0, 200000.0)\"]\nMeans: {\"(18.0, 40.0)\": [0.3, -0.3], \"(40.0, 90.0)\": [-0.4, 0.4]}\nLower Bounds (95%-Confidence Interval): {\"(18.0, 40.0)\": [0.202, -0.398], \"(40.0, 90.0)\": [-0.498, 0.302]}\nUpper Bounds (95%-Confidence Interval): {\"(18.0, 40.0)\": [0.398, -0.202], \"(40.0, 90.0)\": [-0.302, 0.498]}";

function live_pair_graph_png() -> string {
    baml.media.Image.from_file("baml_src/tests/live/age_income_pair.png", "image/png").base64()
}

// The decimal numbers of `text`, such as "0.8" or "-0.6".
function decimals_of(text: string) -> string[] {
    baml.regex
        .new("-?\\d+\\.\\d+")
        .match_all(text)
        .map((found) -> { found.text })
}

// True when each decimal number of `reply` has the value of a decimal number of `graph_text`. The values are compared,
// not the digits, because "0.40" quotes the 0.4 of the graph. A number with no minus sign matches a value of either
// sign, because a reply can say "lowers the score by 0.3" for a score of -0.3.
function quotes_only_numbers_of(reply: string, graph_text: string) -> bool {
    let graph_values = decimals_of(graph_text).map((number) -> { float.parse(number) });
    decimals_of(reply).every((number) -> {
        let value = float.parse(number);
        let unsigned = !number.starts_with("-");
        graph_values.some((graph_value) -> {
            graph_value == value || (unsigned && graph_value == -value)
        })
    })
}

// True when `text` quotes no decimal number, or marks its numbers as estimates. A value read from a picture is an
// estimate, so a description of an image must not state one as exact.
function marks_numbers_as_estimates(text: string) -> bool {
    let estimate = baml.regex.new(
        "(?i)\\b(about|approximately|around|roughly|nearly|estimated?|close to)\\b|~",
    );
    decimals_of(text).length() == 0 || estimate.has_match(text)
}

testset "Live" {
    test "difficulty proposal: one rating for each input, with its exact name, and a past fact is the hardest" {
        let ratings = ProposeFeatureDifficulty(
            `
                - "monthly savings" (continuous), current value 200
                - "number of past defaults" (continuous), current value 2
            `,
            default_graph_options(),
        );
        log_reply(ratings.to_string());
        assert.equal(
            ratings
                .map((rating) -> { rating.feature })
                .sort_by_key((name) -> { name }),
            ["monthly savings", "number of past defaults"],
        );
        let past = ratings.find((rating) -> { rating.feature == "number of past defaults" });
        assert.equal(past?.difficulty, Difficulty.VeryHard)
    }

    test "layperson counterfactual: no model numbers, within the sentence limit, names the input" {
        let text = LocalCounterfactual(
            "The model denies loans mainly because of low income and a high debt ratio.",
            live_layperson_facts(),
            live_layperson_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(text);
        assert.is_true(text.includes("income"));
        // the target bin "[4.5e+04, 5e+04)" may be written as "45,000", "45 000" or "45k"
        assert.is_true(
            baml.regex
                .new("4\\.5e\\+?04|45[,. ]?000|45k")
                .has_match(text),
        );
        assert.is_true(
            !text.includes("0.83") && !text.includes("1.37") && !text.includes("2.91"),
        );
        assert.is_true(!text.includes("%"));
        assert.is_true(count_sentences(text) <= 3)
    }

    test "layperson sufficient reason: says the other inputs cannot change the outcome" {
        let text = LocalSufficientReason(
            "The model denies loans mainly because of low income and a high debt ratio.",
            live_layperson_facts(),
            live_layperson_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(text);
        assert.is_true(text.to_lower_case().includes("income"));
        assert.is_true(text.to_lower_case().includes("age"));
        assert.is_true(!text.includes("0.04"));
        assert.is_true(count_sentences(text) <= 3)
    }

    test "layperson completions: approximate wording and no percentages" {
        let text = LocalCompletions(
            "The model denies loans mainly because of low income and a high debt ratio.",
            live_layperson_facts(),
            live_layperson_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(text);
        assert.is_true(!text.includes("71") && !text.includes("%"));
        assert.is_true(count_sentences(text) <= 3)
    }

    test "data scientist counterfactual: keeps the figures from the facts and gives 0.82 to the new class" {
        let text = LocalCounterfactual(
            "The model denies loans mainly because of low income and a high debt ratio.",
            live_data_scientist_facts(),
            live_data_scientist_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(text);
        // the target bin "[4.5e+04, 5e+04)" may be written as "45,000", "45 000" or "45k"
        assert.is_true(
            baml.regex
                .new("2\\.91|4\\.5e\\+?04|45[,. ]?000|45k")
                .has_match(text),
        );
        // 0.82 is the probability of "loan approved", the class after the changes
        assert.is_true(!ties_figure_to_denial(text, "0.82"))
    }

    test "regressor counterfactual: names the input and the new value, and keeps the new value apart from the old one" {
        let text = LocalCounterfactual(
            "The model predicts the price of a house, mainly from its living area.",
            live_regressor_facts(),
            live_layperson_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(text);
        assert.is_true(text.to_lower_case().includes("area"));
        assert.is_true(baml.regex.new("198[,. ]?000|198k").has_match(text));
        assert.is_true(count_sentences(text) <= 3)
    }

    test "multiclass counterfactual of a target class: names the new class, and does not call the set the smallest" {
        let text = LocalCounterfactual(
            "The model recommends a plan to each customer, mainly from the monthly usage.",
            live_multiclass_facts(),
            live_layperson_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(text);
        assert.is_true(text.to_lower_case().includes("premium"));
        assert.is_true(text.to_lower_case().includes("usage"));
        assert.is_true(
            !text.to_lower_case().includes("smallest") && !text.to_lower_case().includes("fewest"),
        );
        assert.is_true(count_sentences(text) <= 3)
    }

    test "sufficient reason with no proof of its size: the set is not called the smallest" {
        let facts = LocalFactTexts {
            prediction: live_regressor_facts().prediction,
            counterfactual: live_regressor_facts().counterfactual,
            sufficient_reason: `{"exists": true, "features": ["living_area", "age_of_house"], "is_optimal": false, "features_not_needed": ["garage"], "asked_for_a_guarantee_even_if_the_model_is_somewhat_off": true, "rare_values_left_out": true}`,
            completions: live_regressor_facts().completions,
        };
        let text = LocalSufficientReason(
            "The model predicts the price of a house, mainly from its living area.",
            facts,
            live_layperson_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(text);
        assert.is_true(text.to_lower_case().includes("garage"));
        assert.is_true(!text.to_lower_case().includes("smallest"));
        assert.is_true(count_sentences(text) <= 3)
    }

    test "counterfactual at confidence level 0: no claim that the flip survives uncertainty" {
        // with confidence_level=0 and min_support=0 no score moved and no value was left out
        let facts = LocalFactTexts {
            prediction: live_data_scientist_facts().prediction,
            counterfactual: `{"flip_possible": true, "changes": [{"feature": "income", "from": "[1.8e+04, 2.4e+04)", "to": "[4.5e+04, 5e+04)", "score_change": -2.91}], "number_of_changes": 1, "is_optimal": true, "after_the_changes": {"predicted_class": "loan approved", "probability": 0.82}, "asked_for_a_flip_at_confidence": 0, "rare_values_left_out": false, "min_support": 0}`,
            sufficient_reason: live_data_scientist_facts().sufficient_reason,
            completions: live_data_scientist_facts().completions,
        };
        let text = LocalCounterfactual(
            "The model denies loans mainly because of low income and a high debt ratio.",
            facts,
            live_data_scientist_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(text);
        let lower = text.to_lower_case();
        assert.is_true(lower.includes("income"));
        // a reply may say that the facts make no claim about uncertainty, so the check looks for the claim itself: a
        // flip that holds "even if" or "despite" the uncertainty
        assert.is_true(
            !baml.regex
                .new(
                    "(even if|even when|even with|despite|regardless of)[^.]*(uncertain|confidence interval|somewhat off|unfavou?rable)",
                )
                .has_match(lower),
        );
        assert.is_true(!lower.includes("realistic"))
    }

    test "explain_local: three explanations, each non-empty, usage reported" {
        let result = explain_local(
            "The model denies loans mainly because of low income and a high debt ratio.",
            live_layperson_facts(),
            live_layperson_guidance(),
            3,
            default_graph_options(),
        );
        log_reply(result.counterfactual);
        log_reply(result.sufficient_reason);
        log_reply(result.completions);
        assert.is_true(result.counterfactual.length() > 0);
        assert.is_true(result.sufficient_reason.length() > 0);
        assert.is_true(result.completions.length() > 0);
        assert.is_true(result.usage.input_tokens > 0);
        assert.is_true(result.usage.output_tokens > 0)
    }

    test "summarize_ebm: says that the summary leaves out the pair term" {
        let result = summarize_ebm(
            "age: 0.80\nincome: 0.50",
            "age: The risk rises with age, with a jump after 60.\n\nincome: The risk falls as the income grows.",
            3,
            default_graph_options(),
            omitted_terms = ["age & income"],
        );
        log_reply(result.text);
        let text = result.text.to_lower_case();
        assert.is_true(text.includes("interaction") || text.includes("pair"));
        assert.is_true(text.includes("age") && text.includes("income"));
        assert.is_true(count_sentences(result.text) <= 4)
    }

    test "describe_graph_cot: names the feature and respects the sentence limit" {
        let graph = "{\"feature_name\": \"age\", \"type\": \"continuous\", \"mean\": {\"18-30\": 0.8, \"30-50\": 0.0, \"50-90\": -0.6}}";
        let result = describe_graph_cot(graph, 3, default_graph_options());
        log_reply(result.text);
        assert.is_true(result.text.to_lower_case().includes("age"));
        assert.is_true(count_sentences(result.text) <= 4);
        assert.is_true(result.usage.input_tokens > 0)
    }

    test "describe_graph_cot: a multiclass graph is read class against class" {
        // "young" leads at low ages and "old" at high ages; a good answer names both classes and the change of lead
        let graph = "Feature Name: age\nFeature Type: continuous\nClass: young\nMeans: {\"(18, 30)\": 1.5, \"(30, 50)\": 0.0, \"(50, 90)\": -1.5}\nClass: middle\nMeans: {\"(18, 30)\": 0.0, \"(30, 50)\": 0.5, \"(50, 90)\": 0.0}\nClass: old\nMeans: {\"(18, 30)\": -1.5, \"(30, 50)\": -0.5, \"(50, 90)\": 1.5}";
        let result = describe_graph_cot(graph, 4, default_graph_options());
        log_reply(result.text);
        let text = result.text.to_lower_case();
        assert.is_true(text.includes("young") && text.includes("old"));
        assert.is_true(count_sentences(result.text) <= 5)
    }

    test "describe_graph_cot: a ModelSpec sends the requests to the chosen model" {
        let graph = "{\"feature_name\": \"age\", \"type\": \"continuous\", \"mean\": {\"18-30\": 0.8, \"30-50\": 0.0, \"50-90\": -0.6}}";
        let model = ModelSpec {
            provider: "openrouter",
            model: "openrouter/free",
            api_key_env: "OPENROUTER_API_KEY",
            base_url: null,
            temperature: null,
            max_output_tokens: null,
            headers: null,
            max_retries: null,
            timeout_seconds: null,
        };
        let result = describe_graph_cot(graph, 3, default_graph_options(), model = model);
        log_reply(result.text);
        assert.is_true(result.text.to_lower_case().includes("age"));
        assert.is_true(result.usage.output_tokens > 0)
    }

    test "answer_benchmark_question: the final turn follows the requested format" {
        let question = "A model's graph for feature x has mean value 2.0 for x < 5 and -1.0 for x >= 5. Is the function decreasing in x? Think step by step.";
        let result = answer_benchmark_question(question, "'yes' or 'no'");
        log_reply(result.text);
        // The step function is decreasing but not strictly, so a careful model may answer either way. The LiveBenchmark
        // tests check the answers; this test checks only that the final turn is the bare answer.
        let answer = result.text.trim().to_lower_case();
        assert.is_true(baml.regex.new("^\\W*(yes|no)\\W*$").has_match(answer))
    }

    test "describe_graph_cot in vision mode: names the feature and calls the values that it reads estimates" {
        let result = describe_graph_cot(
            null,
            3,
            default_graph_options(),
            png_base64 = live_age_graph_png(),
        );
        log_reply(result.text);
        assert.is_true(result.text.to_lower_case().includes("age"));
        assert.is_true(count_sentences(result.text) <= 4);
        assert.is_true(marks_numbers_as_estimates(result.text))
    }

    test "describe_graph_cot in mixed mode: every decimal number of the reply comes from the graph text" {
        let result = describe_graph_cot(
            LIVE_AGE_GRAPH_TEXT,
            3,
            default_graph_options(),
            png_base64 = live_age_graph_png(),
        );
        log_reply(result.text);
        assert.is_true(result.text.to_lower_case().includes("age"));
        assert.is_true(quotes_only_numbers_of(result.text, LIVE_AGE_GRAPH_TEXT))
    }

    test "describe_graph_cot of a pair term: names both features, within the sentence limit" {
        let result = describe_graph_cot(
            LIVE_PAIR_GRAPH_TEXT,
            3,
            default_graph_options(),
            pair_term = true,
        );
        log_reply(result.text);
        let text = result.text.to_lower_case();
        assert.is_true(text.includes("age") && text.includes("income"));
        assert.is_true(count_sentences(result.text) <= 4);
        assert.is_true(quotes_only_numbers_of(result.text, LIVE_PAIR_GRAPH_TEXT))
    }

    test "describe_graph_cot of a pair term in vision mode: names both features and calls the values estimates" {
        let result = describe_graph_cot(
            null,
            3,
            default_graph_options(),
            png_base64 = live_pair_graph_png(),
            pair_term = true,
        );
        log_reply(result.text);
        let text = result.text.to_lower_case();
        assert.is_true(text.includes("age") && text.includes("income"));
        assert.is_true(marks_numbers_as_estimates(result.text))
    }

    test "describe_graph_cot of a main effect: names the pair terms of its feature" {
        let result = describe_graph_cot(
            LIVE_AGE_GRAPH_TEXT,
            3,
            default_graph_options(),
            pair_terms = ["age & income"],
        );
        log_reply(result.text);
        let text = result.text.to_lower_case();
        assert.is_true(text.includes("income"));
        assert.is_true(
            text.includes("pair") || text.includes("interaction") || text.includes("joint"),
        );
        assert.is_true(count_sentences(result.text) <= 4)
    }

    test "summarize_ebm: says how the features of an important pair term act together" {
        let result = summarize_ebm(
            "age: 0.80\nincome: 0.50\nage & income: 0.60",
            "age: The risk falls with age.\n\nincome: The risk falls as the income grows.\n\nage & income: A high income lowers the risk of people under 40 and raises the risk of people over 40.",
            3,
            default_graph_options(),
        );
        log_reply(result.text);
        let text = result.text.to_lower_case();
        assert.is_true(text.includes("age") && text.includes("income"));
        assert.is_true(text.includes("40"));
        assert.is_true(count_sentences(result.text) <= 4)
    }

    test "answer_benchmark_question in vision mode: the final turn follows the requested format" {
        let question = "Below is the graph of a generalized additive model (GAM).\n\nFeature Name: age\nThe values of the graph are not in this text. The image above shows the graph: read the values from its axes.\n\nYour task is to determine if the graph is\na) monotone increasing\nb) monotone decreasing\nc) not monotone.\n\nWhat is the correct answer? Think step by step.";
        let result = answer_benchmark_question(
            question,
            "'Increasing', 'Decreasing' or 'Not monotone'",
            png_base64 = live_age_graph_png(),
        );
        log_reply(result.text);
        let answer = result.text.trim().to_lower_case();
        assert.is_true(
            baml.regex
                .new("^\\W*(increasing|decreasing|not monotone)\\W*$")
                .has_match(answer),
        )
    }
}
