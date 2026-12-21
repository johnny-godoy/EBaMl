---
title: Why not another tool?
description: "How EBaMl differs from InterpretML, TalkToEBM, TalkToModel, GAM Changer and GAM Coach: what each tool does, what EBaMl adds, and when to use the other tool."
---

# Why not another tool?

Other projects explain, edit or coach with the same kind of model. EBaMl builds on their ideas, and each of them is the
better choice for some jobs. This page says what each project does, what EBaMl adds to it, and when to use the other
project. The [references](#references) credit each project.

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

## InterpretML

[InterpretML](https://github.com/interpretml/interpret) (Nori et al., 2019) fits the EBM, and it draws the graph of each
term and the contribution of each feature to a prediction. EBaMl needs it: the `interpret` package fits and holds the
model that EBaMl reads.

`interpret` shows a picture of each graph. A reader must still find the pattern in the picture, and a model with many
features has many pictures. EBaMl writes each graph as text, asks an LLM for a description, and summarizes the whole
model. It explains one prediction with a counterfactual and a sufficient reason, which the contribution of each
feature does not give.

## TalkToEBM

[TalkToEBM](https://github.com/interpretml/TalkToEBM) (Lengerich et al., 2023) showed that an LLM can read the graph
text of an EBM, find surprises in it and suggest repairs. It is the work that made the idea clear.

TalkToEBM describes the model as a whole. EBaMl adds the explanation of one prediction, in which Python computes the
facts and the LLM only puts them in words. It adds recourse plans and the edit of a model with a history. The prompts,
the clients and the retries are in [BAML](https://docs.boundaryml.com), so the pipelines run offline on a scripted
client, and `model=` chooses any provider from Python. An MCP server gives the tools to an agent. EBaMl also runs the
accuracy tasks of the TalkToEBM paper: see [Benchmark](benchmark.md).

## TalkToModel

[TalkToModel](https://github.com/dylan-slack/TalkToModel) (Slack et al., 2023) is a conversation about a machine
learning model. A person asks a question in plain language, and the system runs the explanation that fits. It works with
any tabular model.

A black-box model has no exact contributions, so each explanation of such a model is an estimate. An EBM is a sum of
one score for each term, so Python can compute the facts exactly, and the result states what each guarantee means.
`ebaml-chat` gives a conversation about an EBM in the terminal. Use TalkToModel when your model is not an EBM.

## GAM Changer

[GAM Changer](https://github.com/interpretml/gam-changer) (Wang et al., 2021) is a visual tool to edit a generalized
additive model. A person drags the graph of a feature, sees the effect on the performance of the model, and keeps a
history of the edits. It also reads a model that EBaMl saves with `save_gamchanger`.

GAM Changer needs a person at the screen, and it shows the main effects only. EBaMl makes the same kind of edit in
code (`EditSession`), and an agent or a script can make it. The report names the pair terms that can break a rule such
as monotonicity, and the model can have business constraints. Use GAM Changer to explore and to edit by hand. See
[Editing a model](editing.md).

## GAM Coach

[GAM Coach](https://github.com/poloclub/gam-coach) (Wang et al., 2023) is a visual tool for algorithmic recourse. It
uses integer programming to find the changes that turn an unfavorable decision of a GAM into a favorable one. The
person sets which features can change, and the tool shows plans that fit. A study of 41 participants showed that people
prefer such personal plans to generic ones.

EBaMl also solves recourse with integer programs, and the limits of the person work as constraints (`RecourseOptions`).
It adds the sufficient reason of a decision and the completions, and it puts each result in words for a layperson or a
data scientist. The result states whether the plan is the cheapest, and it says when only a solver, and not a proof,
shows it. Use GAM Coach when you want a visual tool for the end user. See [Local explanations](local-explanations.md).

## Why not XGBoost?

A model of boosted trees is a black box. Tools such as SHAP estimate why it made a prediction, and a person cannot edit
the pattern that it learned. An EBM is as accurate as many black-box models, and each of its terms is a graph that
a person can read and edit. [What is an EBM?](what-is-an-ebm.md) has the details and the sources.

## References

Each project below is the work of its authors. EBaMl reuses their ideas, and it does not include their code, except
where [NOTICE](https://github.com/johnny-godoy/EBaMl/blob/main/NOTICE) says so.

- Nori, H., Jenkins, S., Koch, P. and Caruana, R. (2019). InterpretML: A Unified Framework for Machine Learning
  Interpretability. [arXiv:1909.09223](https://arxiv.org/abs/1909.09223).
- Lengerich, B. J., Bordt, S., Nori, H., Nunnally, M. E., Aphinyanaphongs, Y., Kellis, M. and Caruana, R. (2023). LLMs
  Understand Glass-Box Models, Discover Surprises, and Suggest Repairs.
  [arXiv:2308.01157](https://arxiv.org/abs/2308.01157).
- Slack, D., Krishna, S., Lakkaraju, H. and Singh, S. (2023). Explaining machine learning models with interactive natural
  language conversations using TalkToModel. Nature Machine Intelligence.
  [arXiv:2207.04154](https://arxiv.org/abs/2207.04154).
- Wang, Z. J., Kale, A., Nori, H., Stella, P., Nunnally, M., Chau, D. H., Vorvoreanu, M., Wortman Vaughan, J. and
  Caruana, R. (2021). GAM Changer: Editing Generalized Additive Models with Interactive Visualization.
  [arXiv:2112.03245](https://arxiv.org/abs/2112.03245). The extended version is "Interpretability, Then What?
  Editing Machine Learning Models to Reflect Human Knowledge and Values", KDD 2022,
  [arXiv:2206.15465](https://arxiv.org/abs/2206.15465).
- Wang, Z. J., Wortman Vaughan, J., Caruana, R. and Chau, D. H. (2023). GAM Coach: Towards Interactive and
  User-centered Algorithmic Recourse. CHI 2023. [arXiv:2302.14165](https://arxiv.org/abs/2302.14165).
