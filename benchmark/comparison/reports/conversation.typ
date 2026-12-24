#import "report.typ": *

#let data = results("conversation")

#show: report.with(
  title: "Conversation: EBaMl and TalkToModel",
  question: [Which questions of TalkToModel does the chat of EBaMl answer, and are the answers right?],
)

= Summary

FINDINGS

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
reason must fix the class in the worst case. The chat may answer "cannot tell". That counts as wrong, except for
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
    [All, without the questions that no tool supports], str(data.right_supported.count), share-interval(data.right_supported), [],
    table.hline(),
  ),
) <answers>

DISCUSSION1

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
    [Filter rows by a condition], [no], [No tool selects rows by a value],
    [Count rows or predictions of a group], [no], [No tool counts],
    [Accuracy, mistakes, labels], [no], [The server takes no labels],
    [Any model of scikit-learn], [no], [EBMs only],
    table.hline(),
  ),
) <coverage>

DISCUSSION2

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
