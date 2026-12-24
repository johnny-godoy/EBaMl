#import "report.typ": *

#let texts = results("graph_texts")
#let quiz = results("descriptions")
#let advice = results("advice")

#show: report.with(
  title: "Graphs in words: EBaMl and TalkToEBM",
  question: [What does an LLM get from each tool, what does its description hold, and can the LLM alone give correct recourse from the graphs?],
)

= Summary

FINDINGS

= The original method

TalkToEBM @talktoebm turns each graph of an EBM into a JSON text, simplifies it to fit a token budget, and asks an LLM to
describe it. The authors use GPT-4. They show that the LLM finds surprises in medical data, and they give examples in
place of scores. EBaMl follows the same idea and simplifies with the same rule, so this report measures what differs and
adds a score.

= Part 1: the text of a graph

*Protocol.* Both tools write each term of the same EBMs with a budget of 3000 tokens. A script reads the text back and compares the
score of each bin with the model. _Error_ is the root mean square difference, weighted by the training rows, as a share of the range
of the graph. _EBaMl, strict_ sets the option `overbudget_percent` to 0. The default lets a text pass the budget by 50 %
when a stronger simplification would cost detail.

#figure(
  caption: [The texts of the terms. Tokens are those of the tokenizer of GPT-4.],
  table(
    columns: 7, align: (left, left, right, right, right, right, right),
    table.hline(), table.header([Terms], [Tool], [Written], [Mean tokens], [Most tokens], [Mean error], [Largest error]), table.hline(),
    ..texts.summaries.map(row => row.kind).dedup().map(kind => (
      ..where(texts.summaries, kind: kind).enumerate().map(((position, row)) => (
        if position == 0 { upper(kind.first()) + kind.slice(1) } else [],
        (ebaml: "EBaMl", ebaml-strict: "EBaMl, strict", talktoebm: "TalkToEBM").at(row.tool),
        [#row.written of #row.terms], mean(row.tokens, digits: 0), if row.tokens == none [–] else { str(row.most_tokens) },
        if row.mean_error == none [–] else { percent(row.mean_error.mean, digits: 2) }, if row.largest_error == none [–] else { percent(row.largest_error, digits: 1) },
      )).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <texts>

DISCUSSION1

= Part 2: what a description holds

*Protocol.* The same LLM (#raw(quiz.writer)) writes the description of 12 graphs with each tool, twice. A second LLM (#raw(quiz.reader))
reads one description and answers up to nine questions about the graph: which of two values has the higher
score, and whether a value raises or lowers the prediction. The model gives the right answers. The reader can answer
"cannot tell". Two controls bound the score: _no description_ gives the reader only the name of the feature, and _graph
text_ gives it the JSON text itself.

#let sources = (("ebaml", "EBaMl"), ("talktoebm", "TalkToEBM"), ("graph text", "Graph text"), ("nothing", "No description"))
#figure(
  caption: [The answers of the reader. The interval is a 95 % bootstrap interval over the descriptions.],
  grid(
    columns: (1fr, 1fr), column-gutter: 14pt,
    panel("Right answers", sources.map(((key, name)) => (name, only(quiz.summaries, source: key).correct, key == "ebaml")), ticks: (0, 0.5, 1), show-value: value => percent(value), label-width: 2.4cm),
    panel("Wrong answers", sources.map(((key, name)) => (name, only(quiz.summaries, source: key).wrong, key == "ebaml")), ticks: (0, 0.5, 1), show-value: value => percent(value), label-width: 2.4cm),
  ),
) <quiz>

#figure(
  caption: [The same answers as numbers. An answer that is neither right nor wrong is "cannot tell".],
  table(
    columns: 5, align: (left, right, right, right, right),
    table.hline(), table.header([Source], [Texts], [Right], [Wrong], [Words in a text]), table.hline(),
    ..sources.map(((key, name)) => {
      let row = only(quiz.summaries, source: key)
      (name, str(row.texts), share-interval(row.correct), share-interval(row.wrong), fixed(row.words, 0))
    }).flatten(),
    table.hline(),
  ),
) <quiz-table>

DISCUSSION2

= Part 3: recourse in words

*Protocol.* TalkToEBM leaves the reasoning to the LLM. EBaMl computes each fact in Python, and the LLM only writes the words. This
part measures the difference for one task. For 12 rejected people of two datasets:

- _The LLM alone_ gets the text of every graph, the intercept and the values of the person. It gives the class and the
  smallest set of changes that flips it. The prompt explains how an EBM adds its scores.
- _EBaMl_ computes the facts, and the same LLM writes the explanation (`explain_instance`). The second LLM reads only
  these words and lists the changes in them, so an error of the words counts against EBaMl.

The model then checks the changes of both.

#figure(
  caption: [The changes that each way gives, checked by the model. _Fewest_ is the share of people with a valid plan of the smallest size.],
  table(
    columns: 7, align: (left, left, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [People], [Class right], [Plan flips the class], [Fewest], [No usable change]), table.hline(),
    ..advice.summaries.map(row => (
      (diabetes: "Diabetes", german: "German Credit", heloc: "HELOC").at(row.dataset), (ebaml: "EBaMl", llm-alone: "LLM alone").at(row.method), str(row.people),
      share-interval(row.decision_right), share-interval(row.flips), share-interval(row.smallest), str(row.unreadable),
    )).flatten(),
    table.hline(),
  ),
) <advice>

DISCUSSION3

= Limits

- Both LLMs are free models. The paper of TalkToEBM uses GPT-4, and a stronger model can read a graph better. Repeat parts 2 and
  3 with a stronger model before a paper uses them.
- The samples are small: 12 graphs and 24 people. The intervals show it.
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
