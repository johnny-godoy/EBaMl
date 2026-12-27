#import "report.typ": *

#let data = results("conversation")

#let kind-of(name) = only(data.summaries, kind: name)
#let reasons = where(data.answers, kind: "sufficient reason")
// the chat has no labels, so only the question about the accuracy has no tool
#let with-tool = data.answers.filter(answer => answer.kind != "accuracy")
#let first-run = results("earlier/conversation")
#let first-right-of(name) = [#only(first-run.summaries, kind: name).right of #only(first-run.summaries, kind: name).asked]
#let first-reasons = where(first-run.answers, kind: "sufficient reason")
#let right-of(name) = [#kind-of(name).right of #kind-of(name).asked]

#show: report.with(
  title: "Conversation: EBaMl and TalkToModel",
  question: [Which questions of TalkToModel does the chat of EBaMl answer, and are the answers right?],
)

= Summary

- The chat of EBaMl gives the right answer to #percent(data.right.mean) of all questions, and to #with-tool.filter(answer => answer.right).len() of the #with-tool.len() questions that its
  tools support.
- *It counts rows:* #right-of("count rows") questions about the rows of a group, and #right-of("count predictions") about their predictions.
- *Its sufficient reasons hold for realistic values by default.* #reasons.filter(answer => answer.right_if_realistic).len() of #reasons.len() sets fix the class for these values, and #reasons.filter(answer => answer.right).len() for every value. With
  `--min-support 0`, #data.every_value.filter(answer => answer.right).len() of #data.every_value.len() sets fix the class for every value.
- *These scores come after a change that the errors of a first run on the same questions suggested.* The first run has #first-run.answers.filter(answer => answer.right).len() right answers. New questions can score lower.
- This is one free model and #data.answers.len() questions. It is no evidence that one system is better than the other.

= The original method

TalkToModel @talktomodel turns a question into a small program with a language model, and it runs the program on the model
and the data. Its authors measure three things.

#figure(
  caption: [The published results of TalkToModel. This report cannot compare its own numbers with them directly, because the questions, the models and the people differ.],
  table(
    columns: 2, align: (left, left),
    table.hline(), table.header([Measure], [Result]), table.hline(),
    [Questions parsed into the right program, by a fine-tuned T5 Large], [German 63.5 %, COMPAS 66.4 %, Diabetes 76.8 %],
    [Right answers of health workers, against a dashboard], [91.8 %, against 66.1 %],
    [Right answers of graduate students of machine learning, against a dashboard], [100 %, against 62.5 %],
    [Questions of the XAI question bank that the system covers], [30 of 31],
    table.hline(),
  ),
)

= The protocol of this report

TalkToModel needs its own fine-tuned parser and a scikit-learn model, and its study needs people. This report keeps what can run without them: the kinds
of question, each with one right answer.

*Questions.* #data.summaries.len() kinds of question, one for each kind of operation of TalkToModel that has a right answer, and
two that only EBaMl computes (a sufficient reason and the pair terms). Each kind is asked about two people of
German Credit and two of Diabetes, which makes #data.answers.len() questions.

*System.* The shipped command `ebaml-chat` with 100 test rows as its data and the free model #raw(data.writer). Each question starts a new conversation.

*Score.* The model computes the right answer. A probability may differ by 0.02. A change must flip the class of the model, and a sufficient
reason must fix the class in the worst case, for every value of the other features. The report also checks it for the realistic values, that is, the bins with at least 1 % of the training rows, because the
chat uses these by default. The chat may answer "cannot tell". That counts as wrong, except for
the accuracy, where the chat has no labels.

= Results

#figure(
  caption: [The answers for each kind of question.],
  table(
    columns: 4, align: (left, right, right, right),
    table.hline(), table.header([Question], [Asked], [Right], ["Cannot tell"]), table.hline(),
    ..data.summaries.map(row => (upper(row.kind.first()) + row.kind.slice(1), str(row.asked), str(row.right), str(row.abstained))).flatten(),
    table.hline(),
    [All], str(data.answers.len()), share-interval(data.right), [],
    [All, without the accuracy], str(with-tool.len()), str(with-tool.filter(answer => answer.right).len()), [],
    table.hline(),
  ),
) <answers>

#figure(
  caption: [The sets of the chat for the four rows, with each setting of the realistic values.],
  table(
    columns: 3, align: (left, right, right),
    table.hline(), table.header([Setting], [Fixes the class for realistic values], [Fixes the class for every value]), table.hline(),
    ..(([Default (`--min-support 0.01`)], reasons), ([`--min-support 0`], data.every_value)).map(((label, answers)) => (
      label, ..("right_if_realistic", "right").map(field => [#answers.filter(answer => answer.at(field)).len() of #answers.len()]),
    )).flatten(),
    table.hline(),
  ),
) <reasons>

*Sufficient reasons.* The question asks for a set that holds "whatever the values of the other features are", and the score of @answers takes this literally. The default of the chat leaves out rare values, so its sets are smaller and hold
for realistic values only. This is a choice: a person rarely needs a guarantee for a
person who does not exist. No set has 95 % confidence for any of these rows, so the chat gives the set of the model as fitted and says that the uncertainty of the
model can break it.

*A lost answer.* With `--min-support 0`, the chat answers "cannot tell" for #data.every_value.filter(answer => answer.abstained).len() of the #data.every_value.len() rows. Its text names the set of the model as fitted, and
the last line does not repeat it. The prompt asks for that set, and the LLM does not always follow it.

= Two runs

The first run found two faults, and a change of the prompt of the chat asks the LLM to avoid them. A later run asks the same questions again. The LLM answers
differently each time, so a kind can win or lose an answer with no change of the chat.

#figure(
  caption: [The right answers of the two runs, for the kinds that differ. The other kinds have the same score in both runs.],
  table(
    columns: 3, align: (left, right, right),
    table.hline(), table.header([Question], [First run], [This run]), table.hline(),
    ..data.summaries.filter(row => row.right != only(first-run.summaries, kind: row.kind).right).map(row => (
      upper(row.kind.first()) + row.kind.slice(1) + if row.kind == "sufficient reason" { ", for every value" }, first-right-of(row.kind), right-of(row.kind),
    )).flatten(),
    [Sufficient reason, for realistic values], [#first-reasons.filter(answer => answer.right_if_realistic).len() of #first-reasons.len()], [#reasons.filter(answer => answer.right_if_realistic).len() of #reasons.len()],
    table.hline(),
    [All], [#first-run.answers.filter(answer => answer.right).len() of #first-run.answers.len()], [#data.answers.filter(answer => answer.right).len() of #data.answers.len()],
    table.hline(),
  ),
) <runs>

- _A range in place of a value._ The first run names the right features three times, but it answers with a range such as "[46.6, 46.75)" where the question asks for one value. The prompt
  explains the range, and asks for one number inside it. In this run, #data.answers.filter(answer => answer.kind == "change prediction" and not answer.right).len() answer of this kind is wrong, and it gives a range again.
- _"Cannot tell" with an answer at hand._ For two rows, the text of the first run names the set of the model as fitted, and the answer is "cannot tell". The prompt asks for that set, with its limit. In this run, this
  happens only with `--min-support 0`.

The two changes are rules for every chat, and they name no question of this suite. The questions are still the ones that showed the faults, so the second score is not a test on new data.

= What each system covers

#figure(
  caption: [The operations of TalkToModel (its Table 2) and the tools of `ebaml-mcp`.],
  table(
    columns: 3, align: (left, center, left),
    table.hline(), table.header([Operation], [EBaMl], [How]), table.hline(),
    [Predict a row, with the probability], [yes], [Exact, from the model],
    [Change values and predict again], [yes], [Exact, from the model],
    [Feature importance for the model], [yes], [Read from the model],
    [Feature importance for one row], [yes], [Read from the model; TalkToModel estimates it],
    [Counterfactual], [yes], [An integer program; TalkToModel samples with DiCE],
    [Interactions], [yes], [The pair terms of the model; TalkToModel estimates them],
    [Sufficient reason, completions], [yes], [TalkToModel has no such operation],
    [Constraints, edits, history], [yes], [TalkToModel has no such operation],
    [Filter rows by a condition], [yes], [Conditions on the values of the features],
    [Count rows or predictions of a group], [yes], [The number of rows, and the predictions of the model for them],
    [Accuracy, mistakes, labels], [yes], [If the data has a column with the labels],
    [Any model of scikit-learn], [no], [EBMs only],
    table.hline(),
  ),
) <coverage>

Neither system covers the other. TalkToModel starts from the data: it answers questions about groups of rows, for any classifier. EBaMl starts from the model:
it computes exact facts about one prediction, and it changes the graphs. It can count the rows of a group, but it does not search for the groups with the most errors.

= Limits

- The sample is small, with #data.answers.len() questions and one free model, and each question has a fixed wording. TalkToModel tests hundreds of wordings.
- The wording asks for an answer in a fixed form. A person asks more freely.
- The report runs no TalkToModel. A paper needs both systems on the same model and the same questions.
- No person took part. The main claim of TalkToModel rests on its study with people.

= How to run it again

```bash
uv sync --group comparison
# real requests to a free model; needs OPENROUTER_API_KEY
uv run --group comparison python benchmark/run.py comparison conversation
```
