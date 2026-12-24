#import "report.typ": *

#let data = results("conversation")

#let kind-of(name) = only(data.summaries, kind: name)
#let right-of(name) = [#kind-of(name).right of #kind-of(name).asked]

#show: report.with(
  title: "Conversation: EBaMl and TalkToModel",
  question: [Which questions of TalkToModel does the chat of EBaMl answer, and are the answers right?],
)

= Summary

- The chat of EBaMl gives the right answer to #percent(data.right.mean) of all questions, and to #percent(data.right_supported.mean) of the questions that its
  tools support.
- *Its weak point is the sufficient reason: #right-of("sufficient reason").* The facts are right, but the LLM turns "no set with 95 % confidence" into "no set".
- *It cannot count.* No tool of EBaMl counts rows or predictions, and TalkToModel can do both. The chat mostly says that it cannot tell, and does not invent a number.
- This is one free model and #data.answers.len() questions. It is no evidence that one system is better than the other.

#planned[The plan adds a tool that selects and counts rows, and an answer that tells "no reason at 95 % confidence" from "no reason".]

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

*Sufficient reasons.* The default options ask for 95 % confidence, and for three rows no set of features meets that. The chat then says that no set fixes the class.
That is false for the model as it is: a set of four or five features exists for each of the three rows. For the fourth row, the chat reads a sampled share of 1.0
as a guarantee, and names a set that does not fix the class. The facts name the confidence and the sample, and the tool takes another
confidence as an argument, but the LLM uses neither. A stronger LLM may do better. The answer of the tool can also help: a second search
without the confidence bands would tell "no set at 95 %" from "no set".

#pending-note("conversation")

*The two other errors.* For one row, the chat gives the probability of the predicted class 0 as that of class 1. For another row, it names the right
changes, but it gives a range of values where the question asks for one number. The rule of the score was fixed before the run, so this answer counts as wrong.

*Counting.* One of the questions about a count ended with no answer, because the LLM reached its token limit. The chat answered "cannot tell" to the others.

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

Neither system covers the other. TalkToModel starts from the data: it filters, counts and compares groups, for any classifier. EBaMl starts from the model:
it computes exact facts about one prediction, and it changes the graphs. A tool that selects and counts rows would close the largest gap of EBaMl.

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
