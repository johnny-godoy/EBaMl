---
title: Why not another tool?
description: "EBaMl next to InterpretML, TalkToEBM, TalkToModel, GAM Changer, GAM Coach and SHAP: what each tool does, measured results, and what is not measured yet."
---

# Why not another tool?

Other projects explain, edit or coach with the same kind of model. EBaMl builds on their ideas, and each of them is the
better choice for some jobs. This page says what each project does, what EBaMl adds to it, and when to use the other
project. [Credits and references](credits.md) credits each project.

Each section also has measured results on real datasets. The tables come from the
[comparison benchmark](benchmark-comparison.md), and each section links to its report. A report has the method, the
intervals and the limits. The page also says [what is not measured yet](#what-is-not-measured-yet).

We know of no other tool that does all of the following in one package:

- It puts the graphs of an EBM and the facts of one prediction in words, with any LLM.
- It computes each fact in Python, and it names the strength of each guarantee.
- It plans recourse, and it edits the model, with a report and a history.
- It gives all of this to an agent through an MCP server.

## At a glance

| Project | What it does | What EBaMl adds | Use it when |
| --- | --- | --- | --- |
| [InterpretML](#interpretml) | Fits the EBM, draws its graphs, gives the contribution of each feature. | Words for each graph and prediction, recourse, edits and the MCP server. | You need to fit the model, or you read graphs yourself. |
| [TalkToEBM](#talktoebm) | An LLM describes the graphs of an EBM. | A local explanation of one prediction, edits, recourse, any LLM provider and an MCP server. | You want the original experiments of the paper. |
| [TalkToModel](#talktomodel) | A conversation about any tabular model. | Exact facts from an additive model, in place of estimates of a black box. | Your model is not an EBM. |
| [GAM Changer](#gam-changer) | Edit the graphs of a GAM by hand in a visual tool. | Edits in code that an agent can make, with business constraints and a report. | You want to edit by direct manipulation. |
| [GAM Coach](#gam-coach) | A visual tool for the recourse of a person. | Recourse plans and other explanations in words, from Python or an agent. | You want a visual tool for the end user. |
| [SHAP, LIME and Anchors](#shap-lime-and-anchors) | Name the features behind one prediction of any model. | A set of features that is sure to fix the class. | Your model is not an EBM, or a short summary is enough. |

## The measured results in short

**EBaMl is ahead** in these cases:

- It writes the graph text of pair terms and multiclass models, for which TalkToEBM raises an exception.
- Its sufficient reason fixes the class for each person. The rules of Anchors and the top features of a ranking seldom do.
- Its recourse plans are much shorter than those of DiCE, and it plans for multiclass models, which GAM Coach does not.
- Its repair of a broken domain rule leaves the codes of missing records almost in place.

**EBaMl is level** in these cases:

- Its descriptions of graphs answer about as many questions of a reader as those of TalkToEBM.
- Its words give a valid plan as often as an LLM alone that reads every graph.
- Its plans are as short as those of GAM Coach on almost every person, and a new fit of the model accepts them about as often.
- Its edits give the same scores as the same edits in GAM Changer.
- Its graph text has the same error as that of TalkToEBM with the same number of tokens.

### Planned for the next version

The next version aims to improve these points.

| Point | Result | Planned improvement |
| --- | --- | --- |
| Time of a plan | GAM Coach is faster for most models with pair terms, and for five plans at once on data with many bins. | Faster plans for models with pair terms. |
| Sufficient reasons in the chat | The set of features covers the common values of the other features, and the chat does not say so. | An answer that names the values it covers, and an option for every value. |

The next version does not add a study with people. TalkToModel, GAM Changer and GAM Coach each have one, and EBaMl has none.

## InterpretML

[InterpretML](https://github.com/interpretml/interpret) (Nori et al., 2019) fits the EBM, and it draws the graph of each
term and the contribution of each feature to a prediction. EBaMl needs it: the `interpret` package fits and holds the
model that EBaMl reads.

`interpret` shows a picture of each graph. A reader must still find the pattern in the picture, and a model with many
features has many pictures. EBaMl writes each graph as text, asks an LLM for a description, and summarizes the whole
model. It explains one prediction with a counterfactual and a sufficient reason, which the contribution of each
feature does not give.

[SHAP, LIME and Anchors](#shap-lime-and-anchors) has the measured difference between a ranking of the contributions and
a sufficient reason. [GAM Changer](#gam-changer) has the measured difference between two repairs of a graph.

## TalkToEBM

[TalkToEBM](https://github.com/interpretml/TalkToEBM) (Lengerich et al., 2023) showed that an LLM can read the graph
text of an EBM, find surprises in it and suggest repairs. It is the work that made the idea clear.

TalkToEBM describes the model as a whole. EBaMl adds the explanation of one prediction, in which Python computes the
facts and the LLM only puts them in words. It adds recourse plans and the edit of a model with a history. The prompts,
the clients and the retries are in [BAML](https://docs.boundaryml.com), so the pipelines run offline on a scripted
client, and `model=` chooses any provider from Python. An MCP server gives the tools to an agent. EBaMl also runs the
accuracy tasks of the TalkToEBM paper: see [Benchmark](benchmark.md).

**The text of a graph.** Both tools write the same graphs with a budget of 3000 tokens. The default options of EBaMl let
a text pass that budget when a stronger simplification would cost detail. The column "equal tokens" counts the tokens and
stops at the budget, as TalkToEBM does.

--8<-- "docs/generated/comparison-graph-texts.txt"

**The descriptions.** A second LLM answers questions about a graph from the description alone.

--8<-- "docs/generated/comparison-descriptions.txt"

**Recourse in words.** TalkToEBM leaves the reasoning to the LLM, and EBaMl computes the facts. This table tests that
difference with one free LLM. An "LLM alone" is not TalkToEBM: it reads the graph texts of EBaMl.

--8<-- "docs/generated/comparison-advice.txt"

Each explanation of EBaMl names the right class and every target value. The second LLM, which reads the text and lists the
changes, misread one of them. EBaMl compares each explanation with the facts. If the text leaves out a target value, EBaMl asks the LLM once more, and then
it adds the computed changes itself. Read the [report on graphs in words (PDF)](reports/graph-reading.pdf).

## TalkToModel

[TalkToModel](https://github.com/dylan-slack/TalkToModel) (Slack et al., 2023) is a conversation about a machine
learning model. A person asks a question in plain language, and the system runs the explanation that fits. It works with
any tabular model.

A black-box model has no exact contributions, so each explanation of such a model is an estimate. An EBM is a sum of
one score for each term, so Python can compute the facts exactly, and the result states what each guarantee means.
`ebaml-chat` gives a conversation about an EBM in the terminal. Use TalkToModel when your model is not an EBM.

**The answers of the chat.** The questions follow the operations of TalkToModel, and each one has one right answer. The
benchmark does not run TalkToModel, so the table shows EBaMl only, with one free LLM.

--8<-- "docs/generated/comparison-conversation.txt"

For a sufficient reason, the chat gives the set of features that its tool computes. This set covers the common values of the
other features, and the benchmark also tests the rare ones. In the next version, the chat will say which values an answer
covers, and it will be able to include the rare values. In Python, `LocalOptions(min_support=0)` includes them.

Read the [report on the conversation (PDF)](reports/conversation.pdf). It has the published results of TalkToModel.

## GAM Changer

[GAM Changer](https://github.com/interpretml/gam-changer) (Wang et al., 2021) is a visual tool to edit a generalized
additive model. A person drags the graph of a feature, sees the effect on the performance of the model, and keeps a
history of the edits. It also reads a model that EBaMl saves with `save_gamchanger`.

GAM Changer needs a person at the screen, and it shows the main effects only. EBaMl makes the same kind of edit in
code (`EditSession`), and an agent or a script can make it. The report names the pair terms that can break a rule such
as monotonicity, and the model can have business constraints. Use GAM Changer to explore and to edit by hand. See
[Editing a model](editing.md).

**The same edits, and the repair of a rule.** The benchmark makes each edit with the mouse in GAM Changer, and then in
code with EBaMl. GAM Changer and EBaMl align a selection to different neighbors, so the benchmark moves the selection of
an alignment by one bin. It also repairs graphs that break a domain rule, such as a risk that must not fall.

--8<-- "docs/generated/comparison-editing.txt"

On the three other datasets, the two repairs give the same model. Read the [report on editing (PDF)](reports/editing.pdf).

## GAM Coach

[GAM Coach](https://github.com/poloclub/gam-coach) (Wang et al., 2023) is a visual tool for algorithmic recourse. It
uses integer programming to find the changes that turn an unfavorable decision of a GAM into a favorable one. The
person sets which features can change, and the tool shows plans that fit. A study of 41 participants showed that people
prefer such personal plans to generic ones.

EBaMl also solves recourse with integer programs, and the limits of the person work as constraints (`RecourseOptions`).
It adds the sufficient reason of a decision and the completions, and it puts each result in words for a layperson or a
data scientist. The result states whether the plan is the cheapest, and it says when only a solver, and not a proof,
shows it. Use GAM Coach when you want a visual tool for the end user. See [Local explanations](local-explanations.md).

**The plans.** The benchmark also runs [DiCE](https://github.com/interpretml/DiCE) (Mothilal et al., 2020), the
baseline of the GAM Coach paper. DiCE works for any classifier, so it cannot use the graphs of an EBM.

--8<-- "docs/generated/comparison-recourse.txt"

The plans of DiCE survive a new fit more often on some datasets, and they are much longer. The time of EBaMl covers
each local fact, and the time of the other tools covers the plan only.

Some data sets code a missing record as a number, such as -8. A plan that moves a feature to such a code helps nobody. The option
`missing_codes` of `RecourseOptions` keeps these codes out of every plan. Faster plans for models with pair terms are
[planned for the next version](#planned-for-the-next-version). Read the [report on recourse (PDF)](reports/recourse.pdf).

## SHAP, LIME and Anchors

[SHAP](https://github.com/shap/shap) (Lundberg and Lee, 2017) and [LIME](https://github.com/marcotcr/lime) (Ribeiro et
al., 2016) rank the features of one prediction for any model. [Anchors](https://github.com/marcotcr/anchor) (Ribeiro et
al., 2018) gives a short rule that keeps the prediction with a high estimated probability. Use them when your model is
not an EBM, or when a short summary is enough.

A sufficient reason of EBaMl answers a stricter question: which features fix the class for every value of the other
features? The table asks that question of each tool. It is the aim of EBaMl and not of the other tools.

--8<-- "docs/generated/comparison-reasons.txt"

A sufficient reason is longer than a rule of Anchors, because the short rule leaves out features that decide the class. A
counterexample proves it: values of the other features that keep the rule and change the class. The benchmark finds one
for each rule that does not fix the class. In the
[Adult](https://archive.ics.uci.edu/dataset/2/adult) data, Anchors explains the low predicted income of one person with "never
married". Another person of the data is also never married, has a capital gain of 14084, and gets the high income. No
smaller set than the sufficient reason has the guarantee.

The top features of a ranking are a good summary for a typical person, and only the guarantee fails. By default,
EBaMl asks for 95 % confidence first. If no set reaches it, EBaMl says so, and it gives the set that holds for the
model as it is fitted. Read the [report on reasons (PDF)](reports/reasons.pdf).

## Why not XGBoost?

A model of boosted trees is a black box. Tools such as SHAP estimate why it made a prediction, and a person cannot edit
the pattern that it learned. An EBM is as accurate as many black-box models, and each of its terms is a graph that
a person can read and edit. [What is an EBM?](what-is-an-ebm.md) has the details and the sources.

**The accuracy.** The table has 20 tabular tasks with numeric features. No model is tuned, and tuning helps XGBoost more
than an EBM. So the table shows what a user gets without work, and not that an EBM beats a tuned XGBoost.

--8<-- "docs/generated/comparison-accuracy.txt"

Read the [report on accuracy (PDF)](reports/accuracy.pdf).

## What is not measured yet

--8<-- "docs/generated/comparison-pending.txt"

The comparison does not cover these points:

- **People.** No study shows that an explanation of EBaMl helps a person.
- **A strong LLM.** Each result with an LLM uses free models.
- **TalkToModel itself.** The benchmark asks the questions of its paper, but only EBaMl answers them.
- **Completions, audiences, languages and the description of a whole model.** They have tests and no comparison.

The [report of the capabilities (PDF)](reports/capabilities.pdf) lists each capability with its measurement.

[Credits and references](credits.md) names the authors of each project and gives its paper.
