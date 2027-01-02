# EBaMl

[![PyPI](https://img.shields.io/pypi/v/ebaml)](https://pypi.org/project/ebaml/)
[![Python versions](https://img.shields.io/pypi/pyversions/ebaml)](https://pypi.org/project/ebaml/)
[![CI](https://github.com/johnny-godoy/EBaMl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/johnny-godoy/EBaMl/actions/workflows/ci.yml)
[![Docs](https://github.com/johnny-godoy/EBaMl/actions/workflows/docs.yml/badge.svg?branch=main)](https://johnny-godoy.github.io/EBaMl/)
[![Proofs](https://github.com/johnny-godoy/EBaMl/actions/workflows/proofs.yml/badge.svg?branch=main)](https://github.com/johnny-godoy/EBaMl/actions/workflows/proofs.yml)
[![License: MIT](https://img.shields.io/github/license/johnny-godoy/EBaMl)](https://github.com/johnny-godoy/EBaMl/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

<!-- --8<-- [start:intro] -->
EBaMl explains an [Explainable Boosting Machine](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/#ebm) (EBM) in plain words. An EBM is a
[glass-box model](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/#glass-box-model) for tabular data: it adds one learned
[graph](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/#shape-function) for each feature, so a person can read how each feature moves a
prediction. EBaMl gives the graphs and the predictions of an EBM to a large language model (LLM), and returns text that
a data scientist, a customer or a regulator can read.

<img src="https://johnny-godoy.github.io/EBaMl/generated/income-graph.svg" width="640" height="360"
alt="The graph of income in an EBM of synthetic loan data. The score goes up from about -1.6 at low incomes, crosses zero
near 40,000, and stays near +1.3 above 55,000.">

- **Describe a model.** `describe_graph` and `describe_ebm` turn each graph, and the whole model, into a description.
- **Explain one prediction.** `explain_instance` gives a [local explanation](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/#local-explanation):
  what must change to flip the decision, which inputs settle it, and how certain it is. Python computes these facts
  from the scores of the EBM, and the LLM only puts them in words.
- **Edit a model.** `EditSession` changes the graphs to meet a requirement of the business, with a report and a history.
- **Give the model to an agent.** `ebaml-mcp` is an MCP server with tools to read, explain and edit the model.
- **Use any LLM.** The default is the free router of [OpenRouter](https://openrouter.ai). Pass `model=` to use OpenAI,
  Anthropic, Gemini, a local Ollama server or another provider. The LLM gets the graph text and, for a local
  explanation, the values of the input. To keep the data on your machines, use a local model.

Python reads the EBM, and [BAML](https://docs.boundaryml.com) holds the prompts and the LLM clients.
<!-- --8<-- [end:intro] -->

## Why an EBM, and why EBaMl

**Why an EBM instead of XGBoost?** A model of boosted trees, such as XGBoost, is a black box: tools such as SHAP
estimate why it made a prediction. An EBM is a sum of one score for each feature (and for a few pairs of features), so
the contribution of each term is exact, and a person can find a wrong pattern in a graph and edit it. The InterpretML paper says that an EBM "can be
as accurate as many blackbox models" ([Nori et al., 2019](https://arxiv.org/abs/1909.09223)). The fit is somewhat
slower. [What is an EBM?](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/) has the details and the sources.

**What does EBaMl add to `interpret`?** `interpret` fits the EBM, draws its graphs and gives the contribution of each
feature to a prediction. EBaMl adds the words: a description of each graph and of the model, and a local explanation
that a customer can read. It also adds the counterfactual and the sufficient reason of a prediction, edits of single
bins with a history, and the MCP server. [Why EBaMl?](https://johnny-godoy.github.io/EBaMl/why-ebaml/) shows one example from the model to the words.

## Why not another tool?

Other projects explain, edit or coach with the same kind of model, and each of them is the better choice for some jobs.
[Why not another tool?](https://johnny-godoy.github.io/EBaMl/why-not/) says what each one does and what EBaMl adds.

- **InterpretML** fits the EBM and draws its graphs. EBaMl adds the words, and it needs `interpret` to fit the model.
- **TalkToEBM** describes the graphs of an EBM. EBaMl adds the explanation of one prediction, recourse, edits and the
  MCP server, with any LLM.
- **TalkToModel** talks about any tabular model. EBaMl gives exact facts, because an EBM is additive.
- **GAM Changer** edits a GAM by hand. EBaMl edits in code, so that a script or an agent can edit.
- **GAM Coach** is a visual tool for recourse. EBaMl plans recourse from Python or an agent, and puts it in words.

## Quick start

<!-- --8<-- [start:quick-start] -->
Install the package, and set a free [OpenRouter key](https://openrouter.ai/settings/keys) in your shell:

```bash
pip install ebaml
export OPENROUTER_API_KEY=sk-or-...
```

Fit an EBM, and ask for a description of the graph of its first feature:

```python
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.datasets import load_breast_cancer

from ebaml import DescribeGraphRequest, describe_graph

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
ebm = ExplainableBoostingClassifier(interactions=0).fit(X, y)
print(describe_graph(DescribeGraphRequest(ebm, feature_index=0)))
```

The free router picks a model for each request, so the text changes from run to run.
<!-- --8<-- [end:quick-start] -->

## Supported models

EBaMl reads an EBM that is a binary classifier, a regressor or a multiclass classifier, with no pair term or with
pair terms. A term of three or more features raises an `UnsupportedModelError` that gives the fix steps. A pair term
limits the local explanations, the recourse plans, the editing and the MCP server. [Supported models](https://johnny-godoy.github.io/EBaMl/supported-models/) has the table and the limits.

## Learn more

The [documentation](https://johnny-godoy.github.io/EBaMl/) holds the guides:

| Page | Read it to |
| --- | --- |
| [What is an EBM?](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/) | Learn what an EBM is, and why a team uses one. |
| [Why EBaMl?](https://johnny-godoy.github.io/EBaMl/why-ebaml/) | See one graph and one prediction go from the model to the words. |
| [Why not another tool?](https://johnny-godoy.github.io/EBaMl/why-not/) | Compare EBaMl with InterpretML, TalkToEBM, TalkToModel, GAM Changer and GAM Coach. |
| [Setup](https://johnny-godoy.github.io/EBaMl/setup/) | Install from PyPI or from a source checkout, set an API key, and fix setup errors. |
| [Usage](https://johnny-godoy.github.io/EBaMl/usage/) | Describe a graph or a model, and read the options and the errors. |
| [Choosing the model](https://johnny-godoy.github.io/EBaMl/providers/) | Use another LLM provider with `model=`. |
| [Supported models](https://johnny-godoy.github.io/EBaMl/supported-models/) | See which features work with each kind of model, and the limits of pair terms. |
| [Local explanations](https://johnny-godoy.github.io/EBaMl/local-explanations/) | Explain one prediction, and learn what each guarantee means. |
| [Editing a model](https://johnny-godoy.github.io/EBaMl/editing/) | Change the graphs of an EBM to meet a requirement of the business. |
| [MCP server](https://johnny-godoy.github.io/EBaMl/mcp/) | Give an EBM to an agent, and chat with it in the terminal (`ebaml-chat`). |
| [Agent skill](https://johnny-godoy.github.io/EBaMl/agent-skill/) | Teach your coding agent to write code with EBaMl. |
| [Notebooks](https://johnny-godoy.github.io/EBaMl/notebooks/) | Run each feature step by step in a marimo notebook. |
| [API reference](https://johnny-godoy.github.io/EBaMl/api/) | Read every public function and class. |
| [Stability](https://johnny-godoy.github.io/EBaMl/stability/) | See what the public API covers, and which classes you can extend with a promise. |
| [Migration guide](https://johnny-godoy.github.io/EBaMl/migration/) | See what to change in your code for a new MAJOR version. |

## Contributing

Read [CONTRIBUTING.md](https://github.com/johnny-godoy/EBaMl/blob/main/CONTRIBUTING.md) and the
[development guide](https://johnny-godoy.github.io/EBaMl/development/). EBaMl is free software under the
[MIT license](https://github.com/johnny-godoy/EBaMl/blob/main/LICENSE).
