// Port of TalkToEBM's t2ebm/prompts.py and t2ebm/llm.py: prompts, chat clients, CoT pipelines, token accounting.

// Some models behind `openrouter/free` reason mandatorily (reasoning cannot be disabled), and the hidden reasoning tokens
// count against `max_tokens`, so the caps are generous. 16000 stays below the output cap of 16384 tokens of common OpenAI
// models, because these limits are also the defaults of a ModelSpec for any provider.
// Transient failures (rate limits, network, 5xx) are retried; rejected requests are not.
client RouterBase = openai.OpenRouterClient.new(
    model = "openrouter/free",
    api_key = env.OPENROUTER_API_KEY,
    temperature = 0.7,
    max_tokens = 12000,
);

// First assistant turn of each conversation allows a longer answer.
client RouterLongBase = openai.OpenRouterClient.new(
    model = "openrouter/free",
    api_key = env.OPENROUTER_API_KEY,
    temperature = 0.7,
    max_tokens = 16000,
);

client Router = ai.clients.Retry.new(inner = RouterBase, max_attempts = 3);

// The benchmark is scored on one answer per question, so it samples greedily, as TalkToEBM's benchmark does.
client RouterBenchmarkBase = openai.OpenRouterClient.new(
    model = "openrouter/free",
    api_key = env.OPENROUTER_API_KEY,
    temperature = 0.0,
    max_tokens = 16000,
);

client RouterBenchmark = ai.clients.Retry.new(inner = RouterBenchmarkBase, max_attempts = 3);

client RouterLong = ai.clients.Retry.new(inner = RouterLongBase, max_attempts = 3);

class GraphPromptOptions {
    expert_description: string,
    graph_description: string,
    dataset_description: string,
    task_description: string,
}

function default_graph_options() -> GraphPromptOptions {
    GraphPromptOptions {
        expert_description: "an expert statistician and data scientist",
        graph_description: "",
        dataset_description: "",
        task_description: "Describe the general pattern of the graph.",
    }
}

// Prompt text helpers. Pure functions, so the Jinja `{% if %}` blocks become plain BAML.

function graph_system_msg(expert_description: string) -> string {
    `You are ${expert_description}. You interpret global explanations produced by a Generalized Additive Model (GAM). Base every answer on the graph from the user, on any other information you are given, and on your knowledge of the real world. Answer in plain prose paragraphs, because a person reads your answer.`
}

// How to read the series of the classes. Only the graph of a multiclass classifier has "Class: " lines, so the prompt
// of a binary classifier or a regressor gets no text about classes. `items` names the items of the format that repeat,
// and `place` names the unit that holds one score per class: a bin of a feature, or a cell of a pair term.
function multiclass_format(
    graph: string,
    items: string = "3 to 5",
    place: string = "bin",
) -> string {
    if (graph.includes("Class: ")) {
        return `\nA graph of a multiclass classifier repeats items ${items} once for each class, after a line "Class: <name>". In every ${place}, the scores have the same mean over all the classes of the model, including classes that the graph leaves out. Only the differences between the classes change the predicted probabilities, so compare the classes with each other within each ${place}.`;
    };
    ""
}

// The MIME type of the graph images that Python draws. Every provider of `client_builders` reads PNG.
const GRAPH_IMAGE_MIME = "image/png";

// The image of the graph for the user message, or an empty string when the request has no image. An empty
// interpolation adds no part to the message, so a request in text mode has the same body as a request with no image.
function graph_image_part(png_base64: string?) -> image | string {
    if (png_base64) {
        return baml.media.Image.from_base64(png_base64, GRAPH_IMAGE_MIME);
    };
    ""
}

// How to read the graph text, and the text itself.
function graph_text_msg(graph: string) -> string {
    `
        <graph_format>
        The graph is a JSON object. Its keys are the x-axis and its values are the y-axis. For a continuous feature, each key is an interval where the function predicts the same value. For a categorical feature, each key is a possible value of the feature.
        The graph contains these items:
        1. The name of the feature.
        2. The type of the feature (continuous, categorical, or boolean).
        3. The mean values.
        4. The lower bounds of the confidence interval (optional).
        5. The upper bounds of the confidence interval (optional).${multiclass_format(graph)}
        </graph_format>

        <graph>
        ${graph}
        </graph>
    `
}

// How to read the table of a pair term, and the text itself. The main effects of the two features are other graphs, so
// the model must describe the pattern across the two features, and not the effect of one feature alone.
function pair_graph_text_msg(graph: string) -> string {
    `
        <graph_format>
        The graph is the table of a pair term: the joint effect of two features. The model adds the score of the pair term to the main effects of the two features. The main effects are separate graphs, and this graph does not show them.
        The graph contains these items:
        1. The name of the term, in the form "row feature & column feature".
        2. The name and the type of the row feature (continuous or categorical).
        3. The name and the type of the column feature (continuous or categorical).
        4. The "Columns" line: the bins of the column feature, in order.
        5. The mean values: a JSON object whose keys are the bins of the row feature. The value of each key is a list with the score of each column bin, in the order of the "Columns" line.
        6. The lower bounds of the confidence interval (optional), with the same layout as the mean values.
        7. The upper bounds of the confidence interval (optional), with the same layout as the mean values.${multiclass_format(graph, items = "5 to 7", place = "cell")}
        For a continuous feature, each bin is an interval where the function predicts the same value. For a categorical feature, each bin is a possible value of the feature.
        Describe the pattern of the scores across the two features: where the score is high or low, and how the effect of one feature changes with the value of the other.
        </graph_format>

        <graph>
        ${graph}
        </graph>
    `
}

// How to read the image of a graph that comes with no text. A picture gives no exact value, so the model must call each
// value that it reads an estimate: the description must not claim more precision than the input has.
function graph_image_msg() -> string {
    `
        <graph_format>
        The image above is the graph of one feature of the model. The title and the x-axis name the feature, and the y-axis shows the score of the feature, its effect on the prediction. A dashed line marks a score of zero.
        For a continuous feature, a step line shows the score of each interval of the feature, and a shaded band shows the confidence interval. For a categorical or boolean feature, a bar shows the score of each value, and error bars show the confidence interval. The caption under the plot gives the level of the confidence interval. A graph without a caption has no confidence interval.
        If the graph has a legend of classes, the model is a multiclass classifier, and each class has its own series. In every bin, the scores have the same mean over all the classes of the model, so only the differences between the classes change the predicted probabilities. Compare the classes with each other within each bin.
        The image gives no exact values. Read each value from the axes as an estimate, and say that it is an estimate when you quote it, for example "about 0.4", because the reader must not take a value read from a picture as exact.
        </graph_format>
    `
}

// How to read the heat map of a pair term that comes with no text. As for a graph of one feature, every value read from
// the picture is an estimate.
function pair_graph_image_msg() -> string {
    `
        <graph_format>
        The image above is a heat map of a pair term of the model: the joint effect of two features. The title names the term. The x-axis shows the bins of the column feature, and the y-axis shows the bins of the row feature. The model adds the score of the pair term to the main effects of the two features. The main effects are separate graphs, and this image does not show them.
        The color of each cell shows its score: blue for a negative score, white for a score of zero and red for a positive score. The color bar gives the scale. The heat map shows no confidence interval.
        If the image has one panel for each class, the model is a multiclass classifier. In every cell, the scores have the same mean over all the classes of the model, so only the differences between the classes change the predicted probabilities. Compare the classes with each other within each cell.
        Describe the pattern of the scores across the two features: where the score is high or low, and how the effect of one feature changes with the value of the other.
        The image gives no exact values. Read each value from the color bar as an estimate, and say that it is an estimate when you quote it, for example "about 0.4", because the reader must not take a value read from a picture as exact.
        </graph_format>
    `
}

// How to use the image of a graph that comes with its text. The text holds the exact values, so every number of the
// description comes from the text, and the image serves for the shape only.
function graph_text_and_image_msg(graph: string) -> string {
    graph_text_msg(graph)
        + "

"
        + `
            <image_reading>
            The image above shows the same graph as the text in <graph>. The text holds the exact values, so take every number that you quote from the text. Use the image to see the shape of the graph: its trends, jumps, plateaus and the width of the confidence interval.
            </image_reading>
        `
}

// The same for a pair term: the heat map shows the regions of the table, and the text holds every number.
function pair_graph_text_and_image_msg(graph: string) -> string {
    pair_graph_text_msg(graph)
        + "

"
        + `
            <image_reading>
            The image above is a heat map of the same table as the text in <graph>. The text holds the exact values, so take every number that you quote from the text. Use the image to see the shape of the table: the regions of high and low score, and where the effect of one feature changes with the value of the other.
            </image_reading>
        `
}

// The graph part of the user message: the text, the reading of the image, or both. A request needs the text or the
// image, because a description of a graph that the model did not get would be made up. `pair_term` is true for the
// table of a pair term, which has a format of its own.
function graph_content_msg(graph: string?, has_image: bool, pair_term: bool = false) -> string
    throws baml.errors.InvalidArgument
{
    if (graph == null) {
        if (!has_image) {
            throw baml.errors.InvalidArgument {
                message: "a graph request needs the graph text, the graph image or both",
            };
        };
        if (pair_term) {
            return pair_graph_image_msg();
        };
        return graph_image_msg();
    };
    if (pair_term) {
        if (has_image) {
            return pair_graph_text_and_image_msg(graph);
        };
        return pair_graph_text_msg(graph);
    };
    if (has_image) {
        return graph_text_and_image_msg(graph);
    };
    graph_text_msg(graph)
}

function describe_graph_msg(
    graph: string?,
    opts: GraphPromptOptions,
    has_image: bool = false,
    pair_term: bool = false,
) -> string throws baml.errors.InvalidArgument {
    let msg = graph_content_msg(graph, has_image, pair_term = pair_term) + "\n\n";
    if (opts.graph_description.length() > 0) {
        msg = msg + `<graph_description>\n${opts.graph_description}\n</graph_description>\n\n`;
    };
    if (opts.dataset_description.length() > 0) {
        msg =
            msg + `<dataset_description>\n${opts.dataset_description}\n</dataset_description>\n\n`;
    };
    msg + `<task>\n${opts.task_description}\n</task>`
}

// The parts of the model that a description leaves out. The reader of a description cannot see a log warning, so the
// text itself must name them. An empty list gives no block, so a model without such parts gets no text about them.
// `failed_features` are the features whose graph description failed, for example after a rate limit.
function omitted_parts_msg(
    omitted_terms: string[],
    omitted_features: string[],
    failed_features: string[] = [],
) -> string {
    if (omitted_terms.length() + omitted_features.length() + failed_features.length() == 0) {
        return "";
    };
    let msg = "<omitted_parts>\nEach graph description covers one term of the model: the main effect of one feature, or a pair term of two features.\n";
    if (omitted_terms.length() > 0) {
        msg = msg
            + `The model also has these pair terms, and no graph description covers them: ${omitted_terms.join(", ")}.\n`;
    };
    if (omitted_features.length() > 0) {
        msg = msg
            + `These features have no main effect in the model, and no graph description covers them: ${omitted_features.join(", ")}.\n`;
    };
    if (failed_features.length() > 0) {
        msg = msg
            + `The request for the graph description of these features failed, so no graph description covers them: ${failed_features.join(", ")}.\n`;
    };
    msg
        + "Say in one sentence that your answer leaves these parts out, and name each of them, because the reader must know that the answer does not cover the whole model.\n</omitted_parts>\n\n"
}

function summarize_ebm_system_msg(expert_description: string) -> string {
    `You are ${expert_description}. You provide an overall summary of a Generalized Additive Model (GAM). The model consists of different graphs. Each graph shows the effect of one input feature, or the joint effect of a pair of features in a pair term named "feature & feature". Answer in plain prose paragraphs, because a person reads your answer.`
}

function summarize_ebm_msg(
    feature_importances: string,
    graph_descriptions: string,
    dataset_description: string,
    omitted_terms: string[] = [],
    omitted_features: string[] = [],
    failed_features: string[] = [],
) -> string {
    let msg = `
        <feature_importances>
        ${feature_importances}
        </feature_importances>

        <graph_descriptions>
        ${graph_descriptions}
        </graph_descriptions>
    `
        + "\n\n";
    if (dataset_description.length() > 0) {
        msg = msg + `<dataset_description>\n${dataset_description}\n</dataset_description>\n\n`;
    };
    msg
        + omitted_parts_msg(
            omitted_terms,
            omitted_features,
            failed_features = failed_features,
        )
        + `
            <instructions>
            Summarize the model. The importances are global, and there is at most one graph description for each feature and for each pair term.
            The graph of a pair term shows how the effect of one feature changes with the value of the other. If a pair term is important, say how the two features act together, because the reader cannot learn it from the main effects.
            Cover the most important features and their effect on the outcome. Leave out unimportant features and effects, so the summary stays short.
            Include any surprising pattern, because the reader wants to know where the model differs from expectation.
            </instructions>
        `
}

// Request text shared by the second turn and the replay of that turn in the third.
function surprises_request() -> string {
    `
        <instructions>
                Study the graph carefully. Highlight any region that you find surprising or counterintuitive, and name its range or category so the reader can find it. Suggest why the behavior is surprising and what may have caused it.
                </instructions>
    `
}

// The pair terms of the feature of a main-effect graph. The graph shows only part of the effect of the feature, so the
// description must say so and name each pair term. An empty list gives no block.
function pair_terms_msg(pair_terms: string[]) -> string {
    if (pair_terms.length() == 0) {
        return "";
    };
    `<pair_terms>\nThe feature of this graph also acts in these pair terms of the model, and this graph does not show them: ${pair_terms.join(", ")}.\nSay in one sentence that the feature also acts in these pair terms, and name each of them, because the reader must know that the graph shows only part of the effect of the feature.\n</pair_terms>\n\n`
}

function final_description_request(num_sentences: int, pair_terms: string[] = []) -> string {
    pair_terms_msg(pair_terms) + `
        <instructions>
                Describe the graph in at most ${num_sentences} sentences.
                Include the important surprising patterns, because the reader uses them to decide where to look closer.
                The reader knows that the graph is from a Generalized Additive Model (GAM), so leave that background out.
                </instructions>
    `
}

// describe_graph_cot, turn 1: system + describe_graph prompt.
// `graph` is the graph text and `png_base64` the image of the same graph. Text mode passes the text, vision mode the
// image, and mixed mode both. The image comes first in the user message, before the text that refers to it.
// `pair_term` is true for the graph of a pair term.
function GraphFirstPass(
    graph: string?,
    opts: GraphPromptOptions,
    png_base64: string? = null,
    pair_term: bool = false,
) -> string {
    client: RouterLong
    prompt: `
        ${role("system")}
        ${graph_system_msg(opts.expert_description)}
        ${role("user")}
        ${graph_image_part(png_base64)}
        ${describe_graph_msg(graph, opts, has_image = png_base64 != null, pair_term = pair_term)}
    `
}

// Turn 2: surprising regions. `first_pass` is the assistant reply from turn 1.
function GraphSurprises(
    graph: string?,
    first_pass: string,
    opts: GraphPromptOptions,
    png_base64: string? = null,
    pair_term: bool = false,
) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${graph_system_msg(opts.expert_description)}
        ${role("user")}
        ${graph_image_part(png_base64)}
        ${describe_graph_msg(graph, opts, has_image = png_base64 != null, pair_term = pair_term)}
        ${role("assistant")}
        ${first_pass}
        ${role("user")}
        ${surprises_request()}
    `
}

// Turn 3: brief final description. `pair_terms` are the pair terms of the feature of a main-effect graph.
function GraphFinalDescription(
    graph: string?,
    first_pass: string,
    surprises: string,
    num_sentences: int,
    opts: GraphPromptOptions,
    pair_terms: string[] = [],
    png_base64: string? = null,
    pair_term: bool = false,
) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${graph_system_msg(opts.expert_description)}
        ${role("user")}
        ${graph_image_part(png_base64)}
        ${describe_graph_msg(graph, opts, has_image = png_base64 != null, pair_term = pair_term)}
        ${role("assistant")}
        ${first_pass}
        ${role("user")}
        ${surprises_request()}
        ${role("assistant")}
        ${surprises}
        ${role("user")}
        ${final_description_request(num_sentences, pair_terms = pair_terms)}
    `
}

// summarize_ebm, turn 1.
function EbmSummaryDraft(
    feature_importances: string,
    graph_descriptions: string,
    opts: GraphPromptOptions,
    omitted_terms: string[] = [],
    omitted_features: string[] = [],
    failed_features: string[] = [],
) -> string {
    client: RouterLong
    prompt: `
        ${role("system")}
        ${summarize_ebm_system_msg(opts.expert_description)}
        ${role("user")}
        ${summarize_ebm_msg(feature_importances, graph_descriptions, opts.dataset_description, omitted_terms = omitted_terms, omitted_features = omitted_features, failed_features = failed_features)}
    `
}

// summarize_ebm, turn 2: shorten the draft.
function EbmSummaryShorten(
    feature_importances: string,
    graph_descriptions: string,
    draft: string,
    num_sentences: int,
    opts: GraphPromptOptions,
    omitted_terms: string[] = [],
    omitted_features: string[] = [],
    failed_features: string[] = [],
) -> string {
    client: Router
    prompt: `
        ${role("system")}
        ${summarize_ebm_system_msg(opts.expert_description)}
        ${role("user")}
        ${summarize_ebm_msg(feature_importances, graph_descriptions, opts.dataset_description, omitted_terms = omitted_terms, omitted_features = omitted_features, failed_features = failed_features)}
        ${role("assistant")}
        ${draft}
        ${role("user")}
        <instructions>
        Shorten your summary to at most ${num_sentences} sentences. Keep the most important information, because the reader wants the main effects and surprises. If the input has an <omitted_parts> block, keep the sentence that names the parts that the summary leaves out, because the reader must know that the summary does not cover the whole model.
        </instructions>
    `
}

// Token accounting.

// One request that the provider counted. Python reads the text of the messages in `body`, takes the prose away and
// fits the weights of its token estimate to the tokens of the graph that is left. The sample holds the request body
// only: the headers carry the API key, so they never leave the runtime.
class TokenSample {
    provider: string,
    model: string,
    body: string,
    input_tokens: int,
}

class TokenUsage {
    input_tokens: int,
    output_tokens: int,
    samples: TokenSample[],
}

// An LLM result plus the tokens the provider reported for producing it.
class Counted {
    text: string,
    usage: TokenUsage,
}

function add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage {
    TokenUsage {
        input_tokens: a.input_tokens + b.input_tokens,
        output_tokens: a.output_tokens + b.output_tokens,
        samples: a.samples.concat(b.samples),
    }
}

// The input tokens of one call, with the cached and the cache-write tokens included, or null when the provider
// reported no count. A count that is missing is not zero: a zero would pull the weights of the estimate toward zero.
function input_total(usage: ai.events.Usage) -> int? {
    let uncached = usage.uncached_input_tokens;
    let cached = usage.cached_input_tokens;
    let written = usage.cache_write_input_tokens;
    if (uncached != null || cached != null || written != null) {
        return (uncached ?? 0) + (cached ?? 0) + (written ?? 0);
    };
    usage.input_tokens
}

// The sample of one model call. A call with no request, no usage, no model name or no input count gives no sample.
function sample_of(call: ai.events.ModelCall) -> TokenSample? {
    let usage = call.usage;
    let request = call.http_request;
    let model = call.resolved_model.model;
    if (usage == null || request == null || model == null) {
        return null;
    };
    let total = input_total(usage);
    if (total == null || total < 1) {
        return null;
    };
    TokenSample {
        provider: call.resolved_model.provider,
        model: model,
        body: request.body,
        input_tokens: total,
    }
}

// The samples of every model call in the events of a run, retries included.
function samples_of(events: ai.events.Event[]) -> TokenSample[] {
    let samples: TokenSample[] = [];
    for (let event in events) {
        if let call: ai.events.ModelCall = event {
            let sample = sample_of(call);
            if (sample != null) {
                samples.push(sample);
            };
        };
    }
    samples
}

// Runs one text-producing LLM function and keeps the provider's token usage. A count that the provider did not report
// is zero.
// The tokens of a run, whatever its output type: the sum that the provider reported for each call, and the samples.
function usage_of<Out>(result: ai.RunResult<Out>) -> TokenUsage {
    let usage = TokenUsage {
        input_tokens: 0,
        output_tokens: 0,
        samples: samples_of(result.journal.entries()),
    };
    for (let entry in result.usage) {
        usage = add_usage(usage, TokenUsage {
            input_tokens: entry.usage.input_tokens ?? 0,
            output_tokens: entry.usage.output_tokens ?? 0,
            samples: [],
        });
    }
    usage
}

function run_counted(spec: ai.FunctionSpec<string>, client: ai.Client? = null) -> Counted {
    let result = ai.Agent.new(client = client).run(spec);
    Counted {
        text: result.value,
        usage: usage_of(result),
    }
}

// Entry points called from Python.

// Sends the first request of the graph description chain and returns the token samples of the requests. The sample
// holds the tokens of the input, so a short reply limit in `model` (`max_output_tokens`) keeps the cost low. A reply
// that the limit cuts off is not an error here, and the samples of the requests that were sent still come back. Any
// other error propagates. The scripts use the function to fit the weights of the token estimate of a model.
function sample_graph_tokens(
    graph: string,
    opts: GraphPromptOptions,
    client: ai.Client? = null,
    model: ModelSpec? = null,
) -> TokenSample[] {
    let samples: TokenSample[] = [];
    let agent = ai.Agent.new(
        client = select_client(client, model, long_defaults()),
        on_event = (event) -> {
            if let call: ai.events.ModelCall = event {
                let sample = sample_of(call);
                if (sample != null) {
                    samples.push(sample);
                };
            };
        },
    );
    //# A reply that hits the limit raises. The input counts of the request are what this function returns.
    //# Any other error (a rate limit, a refused key) is not a cut-off reply, so it propagates.
    let finished = {
        agent.run(GraphFirstPass@spec(graph, opts));
        true
    } catch (e) {
        ai.errors.FinishReasonError => false,
    };
    samples
}

// `graph` is the graph text and `png_base64` the PNG image of the same graph, in base64. Pass one or both.
// `pair_term` is true for the graph of a pair term. `pair_terms` are the pair terms of the feature of a main-effect
// graph, which the description names.
function describe_graph_cot(
    graph: string?,
    num_sentences: int,
    opts: GraphPromptOptions,
    client: ai.Client? = null,
    model: ModelSpec? = null,
    pair_terms: string[] = [],
    png_base64: string? = null,
    pair_term: bool = false,
) -> Counted {
    //# Check that the model gets a graph before the first paid call
    graph_content_msg(graph, png_base64 != null, pair_term = pair_term);
    //# Three sequential assistant turns, each seeing the previous replies
    let long = select_client(client, model, long_defaults());
    let short = select_client(client, model, short_defaults());
    let first_pass = run_counted(
        GraphFirstPass@spec(graph, opts, png_base64 = png_base64, pair_term = pair_term),
        client = long,
    );
    let surprises = run_counted(
        GraphSurprises@spec(
            graph,
            first_pass.text,
            opts,
            png_base64 = png_base64,
            pair_term = pair_term,
        ),
        client = short,
    );
    let final = run_counted(
        GraphFinalDescription@spec(
            graph,
            first_pass.text,
            surprises.text,
            num_sentences,
            opts,
            pair_terms = pair_terms,
            png_base64 = png_base64,
            pair_term = pair_term,
        ),
        client = short,
    );
    Counted {
        text: final.text,
        usage: add_usage(add_usage(first_pass.usage, surprises.usage), final.usage),
    }
}

// `num_sentences` null keeps the draft summary as is.
function summarize_ebm(
    feature_importances: string,
    graph_descriptions: string,
    num_sentences: int?,
    opts: GraphPromptOptions,
    client: ai.Client? = null,
    model: ModelSpec? = null,
    omitted_terms: string[] = [],
    omitted_features: string[] = [],
    failed_features: string[] = [],
) -> Counted {
    let draft = run_counted(
        EbmSummaryDraft@spec(
            feature_importances,
            graph_descriptions,
            opts,
            omitted_terms = omitted_terms,
            omitted_features = omitted_features,
            failed_features = failed_features,
        ),
        client = select_client(client, model, long_defaults()),
    );
    if (num_sentences == null) {
        return draft;
    };
    let shortened = run_counted(
        EbmSummaryShorten@spec(
            feature_importances,
            graph_descriptions,
            draft.text,
            num_sentences,
            opts,
            omitted_terms = omitted_terms,
            omitted_features = omitted_features,
            failed_features = failed_features,
        ),
        client = select_client(client, model, short_defaults()),
    );
    Counted {
        text: shortened.text,
        usage: add_usage(draft.usage, shortened.usage),
    }
}

// Full EBM description: one chain per feature graph (concurrently), then the summary.
// `graphs[i]` is the text of the graph of `feature_names[i]`. The summary names `omitted_terms` and `omitted_features`.
function describe_ebm(
    feature_names: string[],
    graphs: string[],
    feature_importances: string,
    num_sentences: int,
    graph_sentences: int,
    max_concurrency: int,
    opts: GraphPromptOptions,
    client: ai.Client? = null,
    model: ModelSpec? = null,
    omitted_terms: string[] = [],
    omitted_features: string[] = [],
) -> Counted {
    if (feature_names.length() != graphs.length()) {
        throw baml.errors.InvalidArgument {
            message: "feature_names and graphs must have the same length",
        };
    };
    //# One description chain per graph, at most `max_concurrency` at a time
    let limit = baml.sync.Semaphore.new(max_concurrency);
    let futures = graphs.map((graph) -> {
        spawn with limit {
            describe_graph_cot(graph, graph_sentences, opts, client = client, model = model)
        }
    });
    let described: Counted[] = await baml.future.all(futures);

    let usage = TokenUsage {
        input_tokens: 0,
        output_tokens: 0,
        samples: [],
    };
    let lines: string[] = [];
    let i = 0;
    while (i < described.length()) {
        let item = described[i];
        usage = add_usage(usage, item.usage);
        lines.push(`${feature_names[i]}: ${item.text}`);
        i = i + 1;
    }
    //# Summarize all the per-graph descriptions
    let summary = summarize_ebm(
        feature_importances,
        lines.join("\n\n"),
        num_sentences,
        opts,
        client = client,
        model = model,
        omitted_terms = omitted_terms,
        omitted_features = omitted_features,
    );
    Counted {
        text: summary.text,
        usage: add_usage(usage, summary.usage),
    }
}

// Benchmark (benchmark/): the questions end with "Think step by step.", so turn 1 reasons freely and turn 2
// extracts the final answer in the format the scorer parses.

// `png_base64` is the PNG image of the graph of the question, in base64, for the vision and mixed modes of the
// benchmark. The image comes first in the user message, before the question that refers to it.
function BenchmarkReasoning(question: string, png_base64: string? = null) -> string {
    client: RouterBenchmark
    prompt: `
        ${role("system")}
        ${graph_system_msg("an expert statistician and data scientist")}
        ${role("user")}
        ${graph_image_part(png_base64)}
        ${question}
    `
}

function BenchmarkAnswer(
    question: string,
    reasoning: string,
    answer_format: string,
    png_base64: string? = null,
) -> string {
    client: RouterBenchmark
    prompt: `
        ${role("system")}
        ${graph_system_msg("an expert statistician and data scientist")}
        ${role("user")}
        ${graph_image_part(png_base64)}
        ${question}
        ${role("assistant")}
        ${reasoning}
        ${role("user")}
        <instructions>
        Summarize your response by answering with ${answer_format}. Reply with the answer only, because a program parses your reply.
        </instructions>
    `
}

// `png_base64` is the PNG image of the graph of the question, or null in text mode. Both turns send it.
function answer_benchmark_question(
    question: string,
    answer_format: string,
    client: ai.Client? = null,
    model: ModelSpec? = null,
    png_base64: string? = null,
) -> Counted {
    let selected = select_client(client, model, benchmark_defaults());
    let reasoning = run_counted(
        BenchmarkReasoning@spec(question, png_base64 = png_base64),
        client = selected,
    );
    let answer = run_counted(
        BenchmarkAnswer@spec(
            question,
            reasoning.text,
            answer_format,
            png_base64 = png_base64,
        ),
        client = selected,
    );
    Counted {
        text: answer.text,
        usage: add_usage(reasoning.usage, answer.usage),
    }
}
