#import "report.typ": *

#let texts = results("graph_texts")
#let advice = results("advice")

#let terms(kind, tool) = only(texts.summaries, kind: kind, tool: tool)
#let people(method, field) = where(advice.summaries, method: method).map(row => calc.round(row.at(field).mean * row.people)).sum()
#let everybody = where(advice.summaries, method: "ebaml").map(row => row.people).sum()

#show: report.with(
  title: "Graphs in words: EBaMl and TalkToEBM",
  question: [What does an LLM get from each tool, what does its description hold, and can the LLM alone give correct recourse from the graphs?],
)

= Summary

- *With the same number of real tokens, the graph texts of EBaMl and TalkToEBM have the same error.* The default options of EBaMl give a smaller error, because
  they allow longer texts. EBaMl also writes pair terms and multiclass terms, where TalkToEBM fails.
- *The words of EBaMl and the LLM alone give correct recourse about equally often:* #people("ebaml", "flips") and #people("llm-alone", "flips") of #everybody people. The facts that EBaMl
  computes are right for all #people("ebaml-facts", "flips").
- *Do not claim yet that an LLM needs computed facts.* On these additive models of 8 to 22 features, a free model that reasons did not need them.
#if is-measured("descriptions") [
- *The descriptions of the two tools are level.* A reader answers #percent(only(results("descriptions").summaries, source: "ebaml").correct.mean) of the questions from the text of EBaMl, and
  #percent(only(results("descriptions").summaries, source: "talktoebm").correct.mean) from the text of TalkToEBM. Almost no answer is wrong.
] else [- *The quality of the descriptions is not measured yet* (part 2).]

= The original method

TalkToEBM @talktoebm turns each graph of an EBM into a JSON text, simplifies it to fit a token budget, and asks an LLM to
describe it. The authors use GPT-4. They show that the LLM finds surprises in medical data, and they give examples in
place of scores. EBaMl follows the same idea and simplifies with the same rule, so this report measures what differs and
adds a score.

= Part 1: the text of a graph

*Protocol.* Both tools write each term of the same EBMs with a budget of 3000 tokens. A script reads the text back and compares the
score of each bin with the model. _Error_ is the root mean square difference, weighted by the training rows, as a share of the range
of the graph. _EBaMl, strict_ sets the option `overbudget_percent` to 0. _EBaMl, counted_ is also strict, and it counts the tokens with the tokenizer, as TalkToEBM does,
in place of the estimate of EBaMl. The default lets a text pass the budget by 50 %
when a stronger simplification would cost detail.

#figure(
  caption: [The texts of the terms. Tokens are those of the tokenizer of GPT-4.],
  table(
    columns: 7, align: (left, left, right, right, right, right, right),
    table.hline(), table.header([Terms], [Tool], [Written], [Mean tokens], [Most tokens], [Mean error], [Largest error]), table.hline(),
    ..texts.summaries.map(row => row.kind).dedup().map(kind => (
      ..where(texts.summaries, kind: kind).enumerate().map(((position, row)) => (
        if position == 0 { upper(kind.first()) + kind.slice(1) } else [],
        (ebaml: "EBaMl", ebaml-strict: "EBaMl, strict", ebaml-counted: "EBaMl, counted", talktoebm: "TalkToEBM").at(row.tool),
        [#row.written of #row.terms], mean(row.tokens, digits: 0), if row.tokens == none [–] else { str(row.most_tokens) },
        if row.mean_error == none [–] else { percent(row.mean_error.mean, digits: 2) }, if row.largest_error == none [–] else { percent(row.largest_error, digits: 1) },
      )).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <texts>

*Binary classifiers.* With its default options, EBaMl keeps more detail than TalkToEBM: the mean error is #percent(terms("binary", "ebaml").mean_error.mean, digits: 2) against #percent(terms("binary", "talktoebm").mean_error.mean, digits: 2). It pays with longer
texts, and #terms("binary", "ebaml").over_budget of #terms("binary", "ebaml").terms texts pass 3000 tokens. With the strict option, EBaMl uses fewer tokens and has a slightly larger error (#percent(terms("binary", "ebaml-strict").mean_error.mean, digits: 2)). The estimate of the tokens causes
this difference: it has a margin for safety, so the text stops before the budget. With the count of the tokenizer, EBaMl and TalkToEBM have the same mean number of tokens and the same error.
The regressors show the same pattern.

*Other terms.* TalkToEBM raises an exception for each pair term and each multiclass term of this suite, and EBaMl with its default options writes all of them. The largest pair term has
62 times 50 bins. Its bins merge by more than 10 % of the range of the scores, and the text then says how far a score can be from the model. With a strict budget, one multiclass term does not fit.

= Part 2: what a description holds

*Protocol.* The same LLM (#raw(advice.writer)) writes the description of 12 graphs with each tool, twice. A second LLM (#raw(advice.reader))
reads one description and answers up to ten questions about the graph, one at a time: which of two values has the higher
score, and whether a value raises or lowers the prediction. The model gives the right answers. The reader can answer
"cannot tell". Two controls bound the score: _no description_ gives the reader only the name of the feature, and _graph
text_ gives it the JSON text itself.

Each question is a request of its own. A reader that gets all questions about a text in one request answers "cannot tell" to whole
texts that hold the answers, so such a score measures the reader and not the descriptions.

#pending-note("descriptions")

#let sources = (("ebaml", "EBaMl"), ("talktoebm", "TalkToEBM"), ("graph text", "Graph text"), ("nothing", "No description"))
#if is-measured("descriptions") {
  let summaries = results("descriptions").summaries
  let chart(title, field) = panel(
    title,
    sources.map(((key, name)) => (name, only(summaries, source: key).at(field), key == "ebaml")),
    ticks: (0, 0.5, 1), show-value: value => percent(value), label-width: 2.4cm,
  )
  figure(
    caption: [The answers of the reader. The interval is a 95 % bootstrap interval over the descriptions.],
    grid(columns: (1fr, 1fr), column-gutter: 14pt, chart("Right answers", "correct"), chart("Wrong answers", "wrong")),
  )
  figure(
    caption: [The same answers as numbers. An answer that is neither right nor wrong is "cannot tell".],
    table(
      columns: 5, align: (left, right, right, right, right),
      table.hline(), table.header([Source], [Texts], [Right], [Wrong], [Words in a text]), table.hline(),
      ..sources.map(((key, name)) => {
        let row = only(summaries, source: key)
        (name, str(row.texts), share-interval(row.correct), share-interval(row.wrong), fixed(row.words, 0))
      }).flatten(),
      table.hline(),
    ),
  )
}

#if is-measured("descriptions") {
  let replies = results("descriptions").replies
  let score(reply) = reply.answers.zip(reply.keys).filter(((answer, key)) => answer == key).len() / reply.keys.len()
  let mean(graph, source) = {
    let scores = replies.filter(reply => (reply.dataset, reply.feature) == graph and reply.source == source).map(score)
    scores.sum() / scores.len()
  }
  let graphs = replies.map(reply => (reply.dataset, reply.feature)).dedup()
  let differences = graphs.map(graph => mean(graph, "ebaml") - mean(graph, "talktoebm"))
  [
    *The two tools are level.* EBaMl has the higher score on #differences.filter(value => value > 0.0001).len() of the #graphs.len() graphs, and TalkToEBM on
    #differences.filter(value => value < -0.0001).len(). The intervals overlap, so this sample shows no winner. The text of EBaMl is about a fifth longer.

    *The controls hold.* With no description, the reader mostly answers "cannot tell". So it seldom guesses, and a right answer comes from the text. The
    graph text gives the highest score, because it holds each value.

    *The errors are gaps and not false statements.* Almost every lost answer is "cannot tell". Some texts give a turning point as "the high 30s" and not as a
    number. In other cases the text holds the answer and the reader misses it: one text says that the effect is negative from the 40s through the 70s, and the
    reader cannot tell the side of 57. So the scores are too low for both tools, and a stronger reader would raise them.
  ]
}

= Part 3: recourse in words

*Protocol.* TalkToEBM leaves the reasoning to the LLM. EBaMl computes each fact in Python, and the LLM only writes the words. This
part measures the difference for one task. For 12 rejected people of each of three
datasets. The people of HELOC need two or more changes, and one change is enough for almost everybody else:

- _The LLM alone_ gets the text of every graph, the intercept and the values of the person. It gives the class and the
  smallest set of changes that flips it. The prompt explains how an EBM adds its scores.
- _EBaMl_ computes the facts, and the same LLM writes the explanation (`explain_instance`). The second LLM reads only
  these words and lists the changes in them, so an error of the words counts against EBaMl.
- _EBaMl, facts only_ checks the computed changes with no LLM. It shows whether the facts or the words lose a plan.

The model then checks the changes of each way. An answer of the LLM alone can have 32,000 tokens. Each group has 12 people.

#figure(
  caption: [The changes that each way gives, checked by the model. _Fewest_ is the share of people with a valid plan of the smallest size.],
  table(
    columns: 5, align: (left, left, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Class right], [Plan flips the class], [Fewest]), table.hline(),
    ..(("diabetes", "Diabetes"), ("german", "German Credit"), ("heloc", "HELOC")).map(((key, name)) => (
      ..where(advice.summaries, dataset: key).enumerate().map(((position, row)) => (
        if position == 0 { name } else [], (ebaml: "EBaMl", llm-alone: "LLM alone", ebaml-facts: "EBaMl, facts only").at(row.method),
        share-interval(row.decision_right), share-interval(row.flips), share-interval(row.smallest),
      )).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <advice>

*The two ways are level.* The words of EBaMl give a valid plan to #people("ebaml", "flips") of #everybody people, and the LLM alone to #people("llm-alone", "flips"). This is against the
premise that an LLM cannot reason over the graphs of an EBM. The writer is a model that reasons before it answers, and the models have 8 to 22 features and no pair
term. The LLM also reads the graphs in the text format of EBaMl.

*The words keep the facts.* The computed changes flip the class with the fewest changes for #people("ebaml-facts", "smallest") of #everybody people, and the reader finds a valid plan in the texts of #people("ebaml", "flips").

*The wrong classes are errors of the reader.* The reader gives the wrong class for #(everybody - people("ebaml", "decision_right")) of #everybody texts. We read each of these texts, and each one says that the model predicts class 0 now. The reader answers
with class 1, the class after the change. The score counts these answers against EBaMl. In two earlier runs, with other texts, the reader made this error once and 6 times.

*What the prompt decides.* A prompt that does not ask for the target of each change gives a valid plan to 29 of the same 36 people. In the 7 lost cases, the text names the
right features and leaves out the target value. Both prompts have one run, so the difference holds for this writer and these people only.

*A check of each text.* EBaMl reads each text and compares it with the facts. If the value of a target is missing, it asks the LLM once more, and then it adds the computed changes itself. In a run without this check, 9 of the 36
texts left out the value of a target, for example "Glucose from 158 to a lower level". In this run, each of the 36 texts names it, and no text holds the name of a field of the facts. One run of each kind does not show how much of this comes from the check.

*A range as one value.* In the run before this one, 12 of the 36 texts of EBaMl put a range into a sentence that does not fit it, such as "change BMI from 34.2 to from 9.1 to just below 18.3". The example in
the prompt had this form. With another example, the same writer and the same people, no text of this run has the error. As the prompt changed after we read the texts of these people, this is not a test on new people.

*What still reads badly.* Some plans set a feature of HELOC to
the code of a missing record, which no person can do. The option `missing_codes` prevents this, and this run did not use it.

*The price of the LLM alone.* For 8 of the 12 people of HELOC, 8000 tokens were not enough for its reasoning. EBaMl computes the changes in less than a second, with a proof
of the size for this kind of model.

= Limits

- Both LLMs are free models. The paper of TalkToEBM uses GPT-4, and a stronger model can read a graph better. Repeat parts 2 and
  3 with a stronger model before a paper uses them.
- The sample of part 3 is small: #everybody people. The intervals show it.
- We changed part 3 after a first run, because the first version measured the wrong thing. The reader's spelling "checking account" did not match `checking_account`, and the LLM alone
  had 8000 tokens. Each change applies to every method.
- The plans of part 3 can be impossible for a person. Some of them set a feature of HELOC to the code of a missing record.
- The quiz asks for directions and orders. It does not score whether a description names a surprise, which is the main
  claim of the paper of TalkToEBM.
- The reader is an LLM, so a wrong answer can be an error of the reader. The control _graph text_ shows its size.
- In part 3, every person is rejected, so a method that always says "rejected" gets the class right.

= How to run it again

```bash
uv sync --group comparison
uv run --group comparison python benchmark/run.py comparison graph_texts
# real requests to free models; needs OPENROUTER_API_KEY
uv run --group comparison python benchmark/run.py comparison descriptions advice
```
